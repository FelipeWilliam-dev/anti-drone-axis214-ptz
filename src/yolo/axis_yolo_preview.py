from __future__ import annotations

import argparse
import csv
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from typing import Optional

import cv2
from ultralytics import YOLO


DEFAULT_AXIS_IP = "192.168.0.20"
DEFAULT_CAMERA_URL = f"http://{DEFAULT_AXIS_IP}/axis-cgi/mjpg/video.cgi?resolution=CIF"
DEFAULT_MODEL_PATH = Path("models/yolo/yolov8n_drone.pt")


class PreviewServer:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.frame_lock = Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.server: Optional[ThreadingHTTPServer] = None
        self.thread: Optional[Thread] = None

    def update(self, frame):
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self.frame_lock:
            self.latest_jpeg = buffer.tobytes()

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
                    except BrokenPipeError:
                        break
                    except ConnectionResetError:
                        break

            def log_message(self, format, *args):
                return

        self.server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        if self.server:
            self.server.shutdown()


def draw_detection(frame, box, conf: float, label: str):
    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    text = f"{label} {conf:.2f}"
    cv2.putText(
        frame,
        text,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )


def draw_status(frame, status: str, fps: float, detections: int):
    text = f"{status} | FPS: {fps:.1f} | detections: {detections}"
    cv2.putText(
        frame,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Axis MJPEG + YOLOv8n drone preview")

    parser.add_argument("--camera", default=DEFAULT_CAMERA_URL)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--conf", default=0.25, type=float)
    parser.add_argument("--iou", default=0.70, type=float)
    parser.add_argument("--imgsz", default=416, type=int)
    parser.add_argument("--device", default=None)

    parser.add_argument("--duration", default=0, type=float)
    parser.add_argument("--log-csv", default=None)
    parser.add_argument("--log-interval", default=0.10, type=float)

    parser.add_argument("--http-preview", action="store_true", default=True)
    parser.add_argument("--no-http-preview", action="store_false", dest="http_preview")
    parser.add_argument("--preview-host", default="0.0.0.0")
    parser.add_argument("--preview-port", default=8080, type=int)

    parser.add_argument("--display", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo YOLO não encontrado: {model_path}")

    print(f"[INFO] Carregando modelo: {model_path}")
    model = YOLO(str(model_path))

    print(f"[INFO] Abrindo câmera: {args.camera}")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o stream da câmera Axis.")

    preview = None
    if args.http_preview:
        preview = PreviewServer(args.preview_host, args.preview_port)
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
                "center_error_x",
                "center_error_y",
            ],
        )
        csv_writer.writeheader()

    start_time = time.time()
    last_time = start_time
    last_log_time = 0.0
    fps = 0.0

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

            dt = now - last_time
            last_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0 else (0.90 * fps + 0.10 * instant_fps)

            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )

            boxes = results[0].boxes
            detections = 0
            best_conf = 0.0
            best_box = None

            if boxes is not None and len(boxes) > 0:
                detections = len(boxes)

                for box in boxes:
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()

                    if conf > best_conf:
                        best_conf = conf
                        best_box = xyxy

                if best_box is not None:
                    draw_detection(frame, best_box, best_conf, "drone")

            h, w = frame.shape[:2]
            center_error_x = None
            center_error_y = None

            if best_box is not None:
                x1, y1, x2, y2 = best_box
                target_x = (x1 + x2) / 2.0
                target_y = (y1 + y2) / 2.0

                center_error_x = (target_x - (w / 2.0)) / (w / 2.0)
                center_error_y = (target_y - (h / 2.0)) / (h / 2.0)

            status = "DRONE DETECTED" if best_box is not None else "No drone"

            draw_status(frame, status, fps, detections)

            if preview:
                preview.update(frame)

            if args.display:
                cv2.imshow("Axis YOLO preview", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if csv_writer and (elapsed - last_log_time) >= args.log_interval:
                last_log_time = elapsed

                if best_box is None:
                    x1 = y1 = x2 = y2 = ""
                else:
                    x1, y1, x2, y2 = best_box

                csv_writer.writerow(
                    {
                        "timestamp": now,
                        "elapsed": elapsed,
                        "fps": fps,
                        "status": status,
                        "detections": detections,
                        "best_conf": best_conf,
                        "best_x1": x1,
                        "best_y1": y1,
                        "best_x2": x2,
                        "best_y2": y2,
                        "center_error_x": "" if center_error_x is None else center_error_x,
                        "center_error_y": "" if center_error_y is None else center_error_y,
                    }
                )

    finally:
        cap.release()

        if preview:
            preview.stop()

        if csv_file:
            csv_file.close()

        if args.display:
            cv2.destroyAllWindows()

        print("[INFO] Finalizado.")


if __name__ == "__main__":
    main()