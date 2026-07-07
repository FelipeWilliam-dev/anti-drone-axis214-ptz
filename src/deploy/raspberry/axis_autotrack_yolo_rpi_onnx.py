from __future__ import annotations

import argparse
import csv
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from typing import Optional

import cv2
import numpy as np


DEFAULT_AXIS_IP = "192.168.0.20"
DEFAULT_CAMERA_URL = (
    f"http://{DEFAULT_AXIS_IP}/axis-cgi/mjpg/video.cgi?"
    "resolution=CIF&fps=15"
)
DEFAULT_MODEL_PATH = Path("models/yolo/yolov8n_drone.onnx")


class PreviewServer:
    def __init__(self, host: str, port: int, jpeg_quality: int = 65, max_fps: float = 10.0):
        self.host = host
        self.port = port
        self.jpeg_quality = int(jpeg_quality)
        self.min_update_interval = 0.0 if max_fps <= 0 else 1.0 / max_fps
        self.last_update_time = 0.0

        self.frame_lock = Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.server: Optional[ThreadingHTTPServer] = None
        self.thread: Optional[Thread] = None

    def update(self, frame):
        now = time.time()

        if self.min_update_interval > 0 and (now - self.last_update_time) < self.min_update_interval:
            return

        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )

        if not ok:
            return

        with self.frame_lock:
            self.latest_jpeg = buffer.tobytes()

        self.last_update_time = now

    def start(self):
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ["/", "/video"]:
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()

                while True:
                    with preview.frame_lock:
                        jpeg = preview.latest_jpeg

                    if jpeg is None:
                        time.sleep(0.05)
                        continue

                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError):
                        break

            def log_message(self, format, *args):
                return

        self.server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if self.server:
            self.server.shutdown()


class PIDController:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        min_speed: int,
        max_speed: int,
        deadzone: float,
        integral_limit: float,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.deadzone = deadzone
        self.integral_limit = integral_limit

        self.last_error: Optional[float] = None
        self.last_time: Optional[float] = None
        self.integral = 0.0

    def reset(self):
        self.last_error = None
        self.last_time = None
        self.integral = 0.0

    def update(self, error: float, now: float) -> int:
        if abs(error) <= self.deadzone:
            self.reset()
            return 0

        if self.last_time is None:
            dt = 0.0
        else:
            dt = max(1e-6, now - self.last_time)

        derivative = 0.0
        if self.last_error is not None and dt > 0:
            derivative = (error - self.last_error) / dt

        if dt > 0:
            self.integral += error * dt
            self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))

        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        self.last_error = error
        self.last_time = now

        if output == 0:
            return 0

        speed = int(round(output))
        speed = max(-self.max_speed, min(self.max_speed, speed))

        if speed != 0 and abs(speed) < self.min_speed:
            speed = self.min_speed if speed > 0 else -self.min_speed

        return speed


class AxisPTZ:
    def __init__(
        self,
        camera_ip: str,
        min_speed: int,
        max_speed: int,
        command_interval: float,
        deadzone_x: float,
        deadzone_y: float,
        invert_pan: bool,
        invert_tilt: bool,
        enable_ptz: bool,
        kp_x: float,
        ki_x: float,
        kd_x: float,
        kp_y: float,
        ki_y: float,
        kd_y: float,
        integral_limit: float,
    ):
        self.camera_ip = camera_ip
        self.command_interval = command_interval
        self.invert_pan = invert_pan
        self.invert_tilt = invert_tilt
        self.enable_ptz = enable_ptz

        self.pid_pan = PIDController(
            kp=kp_x,
            ki=ki_x,
            kd=kd_x,
            min_speed=min_speed,
            max_speed=max_speed,
            deadzone=deadzone_x,
            integral_limit=integral_limit,
        )
        self.pid_tilt = PIDController(
            kp=kp_y,
            ki=ki_y,
            kd=kd_y,
            min_speed=min_speed,
            max_speed=max_speed,
            deadzone=deadzone_y,
            integral_limit=integral_limit,
        )

        self.last_command_time = 0.0
        self.last_pan_sent = 0
        self.last_tilt_sent = 0
        self.last_event = "init"

    def _request(self, pan: int, tilt: int):
        if not self.enable_ptz:
            self.last_event = f"dry-run pan={pan} tilt={tilt}"
            return

        query = urllib.parse.urlencode({"continuouspantiltmove": f"{pan},{tilt}"})
        url = f"http://{self.camera_ip}/axis-cgi/com/ptz.cgi?{query}"

        try:
            with urllib.request.urlopen(url, timeout=0.80) as response:
                response.read()
            self.last_event = f"sent pan={pan} tilt={tilt}"
        except Exception as exc:
            self.last_event = f"ptz-error {type(exc).__name__}"

    def stop(self, force: bool = False, reset_pid: bool = False):
        now = time.time()

        if reset_pid:
            self.pid_pan.reset()
            self.pid_tilt.reset()

        if not force and (now - self.last_command_time) < self.command_interval:
            self.last_event = "skip-stop-interval"
            return

        if force or self.last_pan_sent != 0 or self.last_tilt_sent != 0:
            self._request(0, 0)
            self.last_pan_sent = 0
            self.last_tilt_sent = 0
            self.last_command_time = now
        else:
            self.last_event = "already-stopped"

    def update_from_box(self, box, frame_width: int, frame_height: int):
        now = time.time()

        x1, y1, x2, y2 = box
        target_x = (x1 + x2) / 2.0
        target_y = (y1 + y2) / 2.0

        center_x = frame_width / 2.0
        center_y = frame_height / 2.0

        error_x = (target_x - center_x) / center_x
        error_y = (target_y - center_y) / center_y

        if (now - self.last_command_time) < self.command_interval:
            self.last_event = "skip-command-interval"
            return error_x, error_y, self.last_pan_sent, self.last_tilt_sent

        pan_speed = self.pid_pan.update(error_x, now)
        tilt_speed = self.pid_tilt.update(error_y, now)

        if self.invert_pan:
            pan_speed *= -1

        if self.invert_tilt:
            tilt_speed *= -1

        if pan_speed == 0 and tilt_speed == 0:
            self.stop(force=False, reset_pid=False)
            self.last_event = "centered"
            return error_x, error_y, 0, 0

        if pan_speed != self.last_pan_sent or tilt_speed != self.last_tilt_sent:
            self._request(pan_speed, tilt_speed)
            self.last_pan_sent = pan_speed
            self.last_tilt_sent = tilt_speed
            self.last_command_time = now
        else:
            self.last_event = "same-command"

        return error_x, error_y, pan_speed, tilt_speed


class OnnxYoloDetector:
    """YOLOv8n ONNX detector without Ultralytics/Torch.

    Expected model output for this project:
    - shape (1, 5, 3549) or (1, 3549, 5)
    - [cx, cy, w, h, conf]
    - coordinates in 416x416 letterboxed model space
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int,
        conf: float,
        iou: float,
        backend: str,
        target: str,
    ):
        self.model_path = str(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

        self.net = cv2.dnn.readNetFromONNX(self.model_path)

        if backend == "opencv":
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        else:
            raise ValueError(f"Backend não suportado: {backend}")

        if target == "cpu":
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            raise ValueError(f"Target não suportado: {target}")

    def _letterbox(self, frame):
        h, w = frame.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)

        pad_x = (self.imgsz - new_w) // 2
        pad_y = (self.imgsz - new_h) // 2

        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        return canvas, scale, pad_x, pad_y

    def predict_best(self, frame):
        h, w = frame.shape[:2]

        image, scale, pad_x, pad_y = self._letterbox(frame)

        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 255.0,
            size=(self.imgsz, self.imgsz),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        output = self.net.forward()

        preds = np.squeeze(output)

        if preds.ndim != 2:
            raise RuntimeError(f"Formato de saída ONNX inesperado: {output.shape}")

        if preds.shape[0] == 5:
            preds = preds.T

        if preds.shape[1] != 5:
            raise RuntimeError(f"Formato de saída ONNX inesperado após reshape: {preds.shape}")

        boxes_xywh = []
        confidences = []

        for cx, cy, bw, bh, conf in preds:
            conf = float(conf)
            if conf < self.conf:
                continue

            x1 = (float(cx) - float(bw) / 2.0 - pad_x) / scale
            y1 = (float(cy) - float(bh) / 2.0 - pad_y) / scale
            x2 = (float(cx) + float(bw) / 2.0 - pad_x) / scale
            y2 = (float(cy) + float(bh) / 2.0 - pad_y) / scale

            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes_xywh.append([int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))])
            confidences.append(conf)

        detections = len(boxes_xywh)

        if detections == 0:
            return 0, None, 0.0

        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh,
            scores=confidences,
            score_threshold=self.conf,
            nms_threshold=self.iou,
        )

        if len(indices) == 0:
            return detections, None, 0.0

        best_idx = None
        best_conf = -1.0

        for idx in np.array(indices).reshape(-1):
            conf = confidences[int(idx)]
            if conf > best_conf:
                best_conf = conf
                best_idx = int(idx)

        x, y, bw, bh = boxes_xywh[best_idx]
        box = [x, y, x + bw, y + bh]

        return detections, box, float(best_conf)


def draw_box(frame, box, conf: float):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)

    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
    cv2.line(frame, (cx - 8, cy), (cx + 8, cy), (0, 255, 255), 2)
    cv2.line(frame, (cx, cy - 8), (cx, cy + 8), (0, 255, 255), 2)

    cv2.putText(
        frame,
        f"drone {conf:.2f}",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )


def draw_center_guides(frame, deadzone_x: float, deadzone_y: float):
    h, w = frame.shape[:2]
    cx = w // 2
    cy = h // 2

    cv2.line(frame, (cx, 0), (cx, h), (255, 255, 255), 1)
    cv2.line(frame, (0, cy), (w, cy), (255, 255, 255), 1)

    dz_w = int((w / 2) * deadzone_x)
    dz_h = int((h / 2) * deadzone_y)

    cv2.rectangle(
        frame,
        (cx - dz_w, cy - dz_h),
        (cx + dz_w, cy + dz_h),
        (255, 255, 255),
        1,
    )


def draw_status(frame, status: str, fps: float, infer_ms: float, event: str, pan: int, tilt: int, ptz_enabled: bool):
    mode = "PTZ ON" if ptz_enabled else "DRY-RUN"
    text1 = f"{status} | {mode} | FPS {fps:.1f} | infer {infer_ms:.0f} ms"
    text2 = f"pan={pan} tilt={tilt} | {event}"

    cv2.putText(frame, text1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    cv2.putText(frame, text2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)


def parse_args():
    parser = argparse.ArgumentParser(description="Raspberry Pi deploy: Axis MJPEG + YOLO ONNX + PD/PTZ")

    parser.add_argument("--camera", default=DEFAULT_CAMERA_URL)
    parser.add_argument("--camera-ip", default=DEFAULT_AXIS_IP)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))

    parser.add_argument("--conf", default=0.70, type=float)
    parser.add_argument("--iou", default=0.70, type=float)
    parser.add_argument("--imgsz", default=416, type=int)

    parser.add_argument("--backend", default="opencv")
    parser.add_argument("--target", default="cpu")

    parser.add_argument("--infer-interval", default=0.10, type=float)
    parser.add_argument("--confirm-frames", default=5, type=int)
    parser.add_argument("--hold-seconds", default=1.5, type=float)

    parser.add_argument("--enable-ptz", default=True, action="store_true")
    parser.add_argument("--ptz-min-speed", default=10, type=int)
    parser.add_argument("--ptz-max-speed", default=80, type=int)
    parser.add_argument("--ptz-command-interval", default=0.12, type=float)
    parser.add_argument("--deadzone-x", default=0.05, type=float)
    parser.add_argument("--deadzone-y", default=0.05, type=float)
    parser.add_argument("--invert-pan", action="store_true")
    parser.add_argument("--invert-tilt", action="store_true", default=True)

    parser.add_argument("--pid-kp-x", default=95.0, type=float)
    parser.add_argument("--pid-ki-x", default=0.0, type=float)
    parser.add_argument("--pid-kd-x", default=12.0, type=float)

    parser.add_argument("--pid-kp-y", default=80.0, type=float)
    parser.add_argument("--pid-ki-y", default=0.0, type=float)
    parser.add_argument("--pid-kd-y", default=9.0, type=float)

    parser.add_argument("--pid-integral-limit", default=0.50, type=float)

    parser.add_argument("--duration", default=0, type=float)
    parser.add_argument("--log-csv", default=None)
    parser.add_argument("--log-interval", default=0.10, type=float)

    parser.add_argument("--http-preview", action="store_true", default=True)
    parser.add_argument("--no-http-preview", action="store_false", dest="http_preview")
    parser.add_argument("--preview-host", default="0.0.0.0")
    parser.add_argument("--preview-port", default=8080, type=int)
    parser.add_argument("--preview-fps", default=8.0, type=float)
    parser.add_argument("--preview-quality", default=60, type=int)

    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo ONNX não encontrado: {model_path}")

    print(f"[INFO] Carregando ONNX: {model_path}")
    detector = OnnxYoloDetector(
        model_path=model_path,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        backend=args.backend,
        target=args.target,
    )

    print(f"[INFO] Abrindo stream: {args.camera}")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o stream da câmera Axis.")

    ptz = AxisPTZ(
        camera_ip=args.camera_ip,
        min_speed=args.ptz_min_speed,
        max_speed=args.ptz_max_speed,
        command_interval=args.ptz_command_interval,
        deadzone_x=args.deadzone_x,
        deadzone_y=args.deadzone_y,
        invert_pan=args.invert_pan,
        invert_tilt=args.invert_tilt,
        enable_ptz=args.enable_ptz,
        kp_x=args.pid_kp_x,
        ki_x=args.pid_ki_x,
        kd_x=args.pid_kd_x,
        kp_y=args.pid_kp_y,
        ki_y=args.pid_ki_y,
        kd_y=args.pid_kd_y,
        integral_limit=args.pid_integral_limit,
    )

    preview = None
    if args.http_preview:
        preview = PreviewServer(
            args.preview_host,
            args.preview_port,
            jpeg_quality=args.preview_quality,
            max_fps=args.preview_fps,
        )
        preview.start()
        print(f"[INFO] Preview HTTP: http://127.0.0.1:{args.preview_port}")

    csv_file = None
    csv_writer = None

    if args.log_csv:
        log_path = Path(args.log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = log_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "timestamp",
                "elapsed",
                "fps",
                "status",
                "detections",
                "best_conf",
                "best_x1",
                "best_y1",
                "best_x2",
                "best_y2",
                "error_x",
                "error_y",
                "pan_request",
                "tilt_request",
                "pan_sent",
                "tilt_sent",
                "ptz_event",
                "ptz_enabled",
                "infer_ran",
                "infer_ms",
            ],
        )
        csv_writer.writeheader()

    start_time = time.time()
    last_frame_time = start_time
    last_log_time = 0.0
    last_detection_time = 0.0
    last_infer_time = 0.0
    last_infer_ms = 0.0

    fps = 0.0
    confirmed_count = 0

    last_box = None
    last_conf = 0.0

    cached_box = None
    cached_conf = 0.0
    cached_detections = 0
    cached_box_time = 0.0

    error_x = ""
    error_y = ""
    pan_request = 0
    tilt_request = 0

    try:
        while True:
            now = time.time()
            elapsed = now - start_time

            if args.duration > 0 and elapsed >= args.duration:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Falha ao ler frame.")
                time.sleep(0.05)
                continue

            dt = now - last_frame_time
            last_frame_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0 else (0.90 * fps + 0.10 * instant_fps)

            h, w = frame.shape[:2]

            infer_ran = False
            should_infer = (now - last_infer_time) >= args.infer_interval

            if should_infer:
                infer_ran = True
                infer_start = time.time()

                detections, best_box, best_conf = detector.predict_best(frame)

                last_infer_ms = (time.time() - infer_start) * 1000.0
                last_infer_time = now

                cached_box = best_box
                cached_conf = best_conf
                cached_detections = detections
                cached_box_time = now
            else:
                if cached_box is not None and (now - cached_box_time) <= (args.infer_interval * 1.5):
                    best_box = cached_box
                    best_conf = cached_conf
                    detections = cached_detections
                else:
                    best_box = None
                    best_conf = 0.0
                    detections = 0

            if best_box is not None:
                confirmed_count += 1
                last_detection_time = now
                last_box = best_box
                last_conf = best_conf
            else:
                confirmed_count = 0

            is_confirmed = best_box is not None and confirmed_count >= args.confirm_frames
            in_hold = best_box is None and (now - last_detection_time) <= args.hold_seconds

            if is_confirmed:
                status = "DRONE DETECTED"

                error_x, error_y, pan_request, tilt_request = ptz.update_from_box(
                    best_box,
                    frame_width=w,
                    frame_height=h,
                )

            elif in_hold:
                status = "DRONE HOLD"
                error_x = ""
                error_y = ""
                pan_request = 0
                tilt_request = 0
                ptz.stop(force=False, reset_pid=True)

            else:
                status = "No drone"
                last_box = None
                last_conf = 0.0
                error_x = ""
                error_y = ""
                pan_request = 0
                tilt_request = 0
                ptz.stop(force=False, reset_pid=True)

            draw_center_guides(frame, args.deadzone_x, args.deadzone_y)

            if best_box is not None:
                draw_box(frame, best_box, best_conf)
            elif in_hold and last_box is not None:
                draw_box(frame, last_box, last_conf)

            draw_status(
                frame,
                status=status,
                fps=fps,
                infer_ms=last_infer_ms,
                event=ptz.last_event,
                pan=pan_request,
                tilt=tilt_request,
                ptz_enabled=args.enable_ptz,
            )

            if preview:
                preview.update(frame)

            if csv_writer and (elapsed - last_log_time) >= args.log_interval:
                last_log_time = elapsed

                if best_box is None:
                    x1 = y1 = x2 = y2 = ""
                    logged_conf = ""
                else:
                    x1, y1, x2, y2 = best_box
                    logged_conf = best_conf

                csv_writer.writerow(
                    {
                        "timestamp": now,
                        "elapsed": elapsed,
                        "fps": fps,
                        "status": status,
                        "detections": detections,
                        "best_conf": logged_conf,
                        "best_x1": x1,
                        "best_y1": y1,
                        "best_x2": x2,
                        "best_y2": y2,
                        "error_x": error_x,
                        "error_y": error_y,
                        "pan_request": pan_request,
                        "tilt_request": tilt_request,
                        "pan_sent": ptz.last_pan_sent,
                        "tilt_sent": ptz.last_tilt_sent,
                        "ptz_event": ptz.last_event,
                        "ptz_enabled": args.enable_ptz,
                        "infer_ran": infer_ran,
                        "infer_ms": last_infer_ms,
                    }
                )

            if preview is None:
                time.sleep(0.001)

    finally:
        print("[INFO] Parando câmera.")
        ptz.stop(force=True, reset_pid=True)

        cap.release()

        if preview:
            preview.stop()

        if csv_file:
            csv_file.close()

        print("[INFO] Finalizado.")


if __name__ == "__main__":
    main()
