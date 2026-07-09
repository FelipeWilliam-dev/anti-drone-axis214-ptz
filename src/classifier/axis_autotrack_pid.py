from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# O módulo axis_contour_onnx.py possui código de inicialização que lê o
# próprio arquivo usando caminho relativo. Após a reorganização do projeto,
# isso falha quando o script é executado a partir da raiz do repositório.
# Por isso, importamos o módulo temporariamente a partir de src/classifier.
_PREVIOUS_CWD = Path.cwd()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    os.chdir(SCRIPT_DIR)
    import axis_contour_onnx as base
finally:
    os.chdir(_PREVIOUS_CWD)

DEFAULT_AXIS_IP = "192.168.0.20"
DEFAULT_CAMERA_URL = (
    f"http://{DEFAULT_AXIS_IP}/axis-cgi/mjpg/video.cgi?"
    "resolution=CIF&fps=15"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "classifier" / "model_float32.onnx"
DEFAULT_LABELS_PATH = PROJECT_ROOT / "models" / "classifier" / "labels.txt"

def new_subtractor():
    return cv2.createBackgroundSubtractorMOG2(
        history=120,
        varThreshold=24,
        detectShadows=False,
    )

class TemplateTracker:
    def __init__(
        self,
        min_score: float = 0.45,
        search_scale: float = 3.0,
        update_rate: float = 0.08,
        min_width: int = 8,
        min_height: int = 8,
    ):
        self.min_score = min_score
        self.search_scale = search_scale
        self.update_rate = update_rate
        self.min_width = min_width
        self.min_height = min_height

        self.template = None
        self.box = None
        self.active = False
        self.last_match_score = 0.0
        self.last_model_score = 0.0

    def reset(self) -> None:
        self.template = None
        self.box = None
        self.active = False
        self.last_match_score = 0.0
        self.last_model_score = 0.0

    def init(self, frame, detection) -> bool:
        x1, y1, x2, y2, model_score = detection

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(frame.shape[1], int(x2))
        y2 = min(frame.shape[0], int(y2))

        width = x2 - x1
        height = y2 - y1

        if width < self.min_width or height < self.min_height:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        crop = gray[y1:y2, x1:x2]

        if crop.size == 0:
            return False

        self.template = crop.copy()
        self.box = (x1, y1, x2, y2)
        self.active = True
        self.last_match_score = 1.0
        self.last_model_score = float(model_score)

        return True

    def update(self, frame):
        if not self.active or self.template is None or self.box is None:
            return None

        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = self.box

        width = x2 - x1
        height = y2 - y1

        if width < self.min_width or height < self.min_height:
            self.reset()
            return None

        pad_x = int(width * self.search_scale)
        pad_y = int(height * self.search_scale)

        sx1 = max(0, x1 - pad_x)
        sy1 = max(0, y1 - pad_y)
        sx2 = min(frame_width, x2 + pad_x)
        sy2 = min(frame_height, y2 + pad_y)

        search_width = sx2 - sx1
        search_height = sy2 - sy1

        if search_width < width or search_height < height:
            self.reset()
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        search_area = gray[sy1:sy2, sx1:sx2]

        result = cv2.matchTemplate(search_area, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_score, _, max_loc = cv2.minMaxLoc(result)

        self.last_match_score = float(max_score)

        if max_score < self.min_score:
            return None

        nx1 = sx1 + max_loc[0]
        ny1 = sy1 + max_loc[1]
        nx2 = nx1 + width
        ny2 = ny1 + height

        new_crop = gray[ny1:ny2, nx1:nx2]

        if new_crop.shape == self.template.shape:
            self.template = cv2.addWeighted(
                self.template,
                1.0 - self.update_rate,
                new_crop,
                self.update_rate,
                0,
            )

        self.box = (nx1, ny1, nx2, ny2)

        return nx1, ny1, nx2, ny2, self.last_model_score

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

        self.last_error = None
        self.last_time = None
        self.integral = 0.0

    def reset(self) -> None:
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
            dt = max(now - self.last_time, 1e-3)

        if dt > 0:
            self.integral += error * dt
            self.integral = max(
                -self.integral_limit,
                min(self.integral, self.integral_limit),
            )

        if self.last_error is None or dt <= 0:
            derivative = 0.0
        else:
            derivative = (error - self.last_error) / dt

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        self.last_error = error
        self.last_time = now

        output = max(-self.max_speed, min(output, self.max_speed))

        if output != 0 and abs(output) < self.min_speed:
            output = self.min_speed if output > 0 else -self.min_speed

        return int(round(output))

class AxisPTZ:

    def __init__(
        self,
        camera_ip: str,
        min_speed: int,
        max_speed: int,
        deadzone_x: float,
        deadzone_y: float,
        invert_pan: bool,
        invert_tilt: bool,
        command_interval: float,
        pid_kp_x: float,
        pid_ki_x: float,
        pid_kd_x: float,
        pid_kp_y: float,
        pid_ki_y: float,
        pid_kd_y: float,
        pid_integral_limit: float,
    ):
        self.url = f"http://{camera_ip}/axis-cgi/com/ptz.cgi"
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.deadzone_x = deadzone_x
        self.deadzone_y = deadzone_y
        self.invert_pan = invert_pan
        self.invert_tilt = invert_tilt
        self.command_interval = command_interval

        self.pid_pan = PIDController(
            kp=pid_kp_x,
            ki=pid_ki_x,
            kd=pid_kd_x,
            min_speed=min_speed,
            max_speed=max_speed,
            deadzone=deadzone_x,
            integral_limit=pid_integral_limit,
        )

        self.pid_tilt = PIDController(
            kp=pid_kp_y,
            ki=pid_ki_y,
            kd=pid_kd_y,
            min_speed=min_speed,
            max_speed=max_speed,
            deadzone=deadzone_y,
            integral_limit=pid_integral_limit,
        )

        self.last_command_at = 0.0
        self.last_pan = None
        self.last_tilt = None

        self.last_error_x = 0.0
        self.last_error_y = 0.0
        self.last_target_x = 0.0
        self.last_target_y = 0.0
        self.last_pan_request = 0
        self.last_tilt_request = 0
        self.last_event = "idle"

    def reset_pid(self) -> None:
        self.pid_pan.reset()
        self.pid_tilt.reset()
        self.last_error_x = 0.0
        self.last_error_y = 0.0
        self.last_pan_request = 0
        self.last_tilt_request = 0

    def _request(self, pan: int, tilt: int) -> None:
        query = urllib.parse.urlencode(
            {"continuouspantiltmove": f"{pan},{tilt}"}
        )
        full_url = f"{self.url}?{query}"

        try:
            with urllib.request.urlopen(full_url, timeout=0.80) as response:
                response.read(1)
        except Exception as exc:
            print(f"[PTZ] Falha ao enviar comando: {exc}", flush=True)

    def stop(self, force: bool = False, reset_pid: bool = False) -> None:
        if reset_pid:
            self.reset_pid()

        if force or self.last_pan != 0 or self.last_tilt != 0:
            self._request(0, 0)
            self.last_pan = 0
            self.last_tilt = 0

    def update_from_box(
        self,
        detection: tuple[int, int, int, int, float],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> str:
        x1, y1, x2, y2, score = detection

        target_x = (x1 + x2) / 2
        target_y = (y1 + y2) / 2

        center_x = frame_width / 2
        center_y = frame_height / 2

        error_x = (target_x - center_x) / center_x
        error_y = (target_y - center_y) / center_y

        self.last_target_x = target_x
        self.last_target_y = target_y
        self.last_error_x = error_x
        self.last_error_y = error_y

        if abs(error_x) <= self.deadzone_x and abs(error_y) <= self.deadzone_y:
            self.stop(reset_pid=True)
            self.last_command_at = now
            self.last_event = f"centered err_x={error_x:.2f} err_y={error_y:.2f}"
            return self.last_event

        if now - self.last_command_at < self.command_interval:
            self.last_event = "skip"
            return "skip"

        pan_speed = self.pid_pan.update(error_x, now)
        tilt_speed = self.pid_tilt.update(error_y, now)

        if self.invert_pan:
            pan_speed *= -1

        if self.invert_tilt:
            tilt_speed *= -1

        self.last_pan_request = pan_speed
        self.last_tilt_request = tilt_speed

        if pan_speed == 0 and tilt_speed == 0:
            self.stop(reset_pid=True)
            self.last_command_at = now
            self.last_event = f"centered err_x={error_x:.2f} err_y={error_y:.2f}"
            return self.last_event

        if pan_speed != self.last_pan or tilt_speed != self.last_tilt:
            self._request(pan_speed, tilt_speed)
            self.last_pan = pan_speed
            self.last_tilt = tilt_speed

        self.last_command_at = now

        self.last_event = (
            f"pid pan={pan_speed} tilt={tilt_speed} "
            f"err_x={error_x:.2f} err_y={error_y:.2f} score={score:.2f}"
        )

        return self.last_event
    

def main() -> None:
    parser = argparse.ArgumentParser()

    # Arquivos e câmera
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, type=Path)
    parser.add_argument("--camera", default=DEFAULT_CAMERA_URL)
    parser.add_argument("--camera-ip", default=DEFAULT_AXIS_IP)

    # Modelo / candidatos
    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--conf", default=0.94, type=float)
    parser.add_argument("--min-area", default=80, type=int)
    parser.add_argument("--max-candidates", default=5, type=int)
    parser.add_argument("--confirm-frames", default=5, type=int)
    parser.add_argument("--proposal-padding", default=0.35, type=float)
    parser.add_argument("--max-area-ratio", default=0.0, type=float)
    parser.add_argument("--dilate-iterations", default=2, type=int)

    # PTZ
    parser.add_argument("--ptz-min-speed", default=10, type=int)
    parser.add_argument("--ptz-max-speed", default=80, type=int)
    parser.add_argument("--ptz-command-interval", default=0.12, type=float)

    # PID inicial: na prática começa como PD, com Ki = 0
    parser.add_argument("--pid-kp-x", default=85.0, type=float)
    parser.add_argument("--pid-ki-x", default=0.0, type=float)
    parser.add_argument("--pid-kd-x", default=12.0, type=float)

    parser.add_argument("--pid-kp-y", default=70.0, type=float)
    parser.add_argument("--pid-ki-y", default=0.0, type=float)
    parser.add_argument("--pid-kd-y", default=9.0, type=float)

    parser.add_argument("--pid-integral-limit", default=0.50, type=float)

    # Centralização
    parser.add_argument("--deadzone-x", default=0.22, type=float)
    parser.add_argument("--deadzone-y", default=0.22, type=float)

    # A Axis ficou correta sem invert-pan e com invert-tilt
    parser.add_argument("--invert-pan", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--invert-tilt", default=True, action=argparse.BooleanOptionalAction)

    # Visualização
    parser.add_argument("--show-candidates", dest="show_candidates", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--hold-seconds", default=1.5, type=float)

    # Tracker
    parser.add_argument("--tracker-min-score", default=0.80, type=float)
    parser.add_argument("--tracker-search-scale", default=3.0, type=float)
    parser.add_argument("--tracker-update-rate", default=0.08, type=float)
    parser.add_argument("--tracker-revalidate-seconds", default=0.85, type=float)
    parser.add_argument("--tracker-revalidate-conf", default=0.94, type=float)
    parser.add_argument("--tracker-max-misses", default=4, type=int)

    # Execução / logs
    parser.add_argument("--duration", default=0.0, type=float)
    parser.add_argument("--http-preview", default=True, action=argparse.BooleanOptionalAction)
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", default=8080, type=int)
    parser.add_argument("--jpeg-quality", default=60, type=int)

    # Por padrão, roda sem janela OpenCV e usa preview HTTP
    parser.add_argument("--display", dest="no_display", action="store_false", default=True)

    parser.add_argument("--log-csv", default="")
    parser.add_argument("--log-interval", default=0.10, type=float)
    args = parser.parse_args()

    print(f"[INFO] Projeto: {PROJECT_ROOT}", flush=True)
    print(f"[INFO] Modelo: {args.model}", flush=True)
    print(f"[INFO] Labels: {args.labels}", flush=True)
    print(f"[INFO] Câmera: {args.camera}", flush=True)

    labels = base.load_labels(args.labels)
    if "drone" not in labels:
        raise SystemExit(f"Label file must contain 'drone'. Found: {labels}")

    drone_index = labels.index("drone")

    net = cv2.dnn.readNetFromONNX(str(args.model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera source {args.camera}")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    subtractor = new_subtractor()

    ptz = AxisPTZ(
        camera_ip=args.camera_ip,
        min_speed=args.ptz_min_speed,
        max_speed=args.ptz_max_speed,
        deadzone_x=args.deadzone_x,
        deadzone_y=args.deadzone_y,
        invert_pan=args.invert_pan,
        invert_tilt=args.invert_tilt,
        command_interval=args.ptz_command_interval,
        pid_kp_x=args.pid_kp_x,
        pid_ki_x=args.pid_ki_x,
        pid_kd_x=args.pid_kd_x,
        pid_kp_y=args.pid_kp_y,
        pid_ki_y=args.pid_ki_y,
        pid_kd_y=args.pid_kd_y,
        pid_integral_limit=args.pid_integral_limit,
    )

    ptz.stop(force=True, reset_pid=True)
    time.sleep(0.3)

    tracker = TemplateTracker(
        min_score=args.tracker_min_score,
        search_scale=args.tracker_search_scale,
        update_rate=args.tracker_update_rate,
    )

    tracker_misses = 0
    last_tracker_revalidate_at = 0.0

    started = time.perf_counter()
    previous = started
    last_print = started
    fps = 0.0

    confirmed_frames = 0
    last_confirmed_at = 0.0
    last_confirmed_detections: list[tuple[int, int, int, int, float]] = []

    last_log_at = 0.0
    log_file = None
    log_writer = None

    if args.log_csv:
        log_path = Path(args.log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        log_file = log_path.open("w", newline="")
        log_writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "time_s",
                "fps",
                "status",
                "source",
                "current_confirmed",
                "tracking_active",
                "holding",
                "confirmed",
                "accepted_count",
                "candidate_count",
                "score",
                "x1",
                "y1",
                "x2",
                "y2",
                "box_cx",
                "box_cy",
                "error_x",
                "error_y",
                "pan_request",
                "tilt_request",
                "pan_sent",
                "tilt_sent",
                "ptz_event",
                "tracker_match",
                "tracker_model",
            ],
        )
        log_writer.writeheader()
        print(f"CSV log: {log_path}", flush=True)

    http_server = None
    if args.http_preview:
        http_server = base.start_http_preview(args.http_host, args.http_port)
        print(f"HTTP preview: http://{args.http_host}:{args.http_port}", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Falha ao ler frame da câmera.", flush=True)
                break

            now = time.perf_counter()
            ptz_busy = False

            candidates: list[tuple[int, int, int, int, float]] = []
            detections: list[tuple[int, int, int, int, float]] = []

            if not ptz_busy:
                for x1, y1, x2, y2 in base.propose_boxes(
                    frame,
                    subtractor,
                    args.min_area,
                    args.max_candidates,
                    args.proposal_padding,
                    args.max_area_ratio,
                    args.dilate_iterations,
                ):
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    score = base.classify_crop(
                        net,
                        crop,
                        args.image_size,
                        drone_index,
                    )

                    candidates.append((x1, y1, x2, y2, score))

                    if score >= args.conf:
                        detections.append((x1, y1, x2, y2, score))

            confirmed_frames = confirmed_frames + 1 if detections else 0
            current_confirmed = confirmed_frames >= args.confirm_frames

            tracked_detection = None
            tracking_active = False

            if current_confirmed:
                best_detection = max(detections, key=lambda item: item[4])

                if tracker.init(frame, best_detection):
                    tracker_misses = 0
                    last_tracker_revalidate_at = now

                last_confirmed_at = now
                last_confirmed_detections = detections

            elif not ptz_busy and tracker.active:
                tracked_detection = tracker.update(frame)

                if tracked_detection is not None:
                    tracking_active = True

                    x1, y1, x2, y2, _ = tracked_detection
                    crop = frame[y1:y2, x1:x2]

                    if (
                        crop.size > 0
                        and now - last_tracker_revalidate_at >= args.tracker_revalidate_seconds
                    ):
                        model_score = base.classify_crop(
                            net,
                            crop,
                            args.image_size,
                            drone_index,
                        )

                        tracker.last_model_score = model_score
                        tracked_detection = (x1, y1, x2, y2, model_score)
                        last_tracker_revalidate_at = now

                        if model_score >= args.tracker_revalidate_conf:
                            tracker_misses = 0
                        else:
                            print(
                                f"[TRACKER] revalidação baixa: {model_score:.3f}; resetando tracker",
                                flush=True,
                            )
                            tracker.reset()
                            tracked_detection = None
                            tracking_active = False
                            ptz.stop(force=True, reset_pid=True)

            holding = (
                not current_confirmed
                and not tracking_active
                and args.hold_seconds > 0
                and len(last_confirmed_detections) > 0
                and now - last_confirmed_at <= args.hold_seconds
            )

            confirmed = bool(current_confirmed or tracking_active or holding)

            visible_detections = (
                detections
                if current_confirmed
                else [tracked_detection]
                if tracking_active and tracked_detection is not None
                else last_confirmed_detections
                if holding
                else []
            )

            ptz_event = "none"
            control_detection = None

            allow_ptz_move = current_confirmed or tracking_active

            if allow_ptz_move and visible_detections:
                control_detection = max(visible_detections, key=lambda item: item[4])
                ptz_event = ptz.update_from_box(
                    control_detection,
                    frame.shape[1],
                    frame.shape[0],
                    now,
                )

                if ptz_event and ptz_event != "skip":
                    print(f"[PTZ] {ptz_event}", flush=True)
            else:
                ptz.stop(reset_pid=True)
                ptz_event = "stop"

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - previous, 1e-6))
            previous = now

            if log_writer is not None and (
                args.log_interval <= 0 or now - last_log_at >= args.log_interval
            ):
                if current_confirmed:
                    source = "detected"
                elif tracking_active:
                    source = "tracking"
                elif holding:
                    source = "hold"
                else:
                    source = "none"

                status = "DRONE DETECTED" if confirmed else "No drone"
                if tracking_active:
                    status = "TRACKING"
                elif holding:
                    status = "DRONE HOLD"

                log_detection = control_detection

                if log_detection is None and visible_detections:
                    log_detection = max(visible_detections, key=lambda item: item[4])

                if log_detection is not None:
                    x1, y1, x2, y2, score = log_detection
                    box_cx = (x1 + x2) / 2
                    box_cy = (y1 + y2) / 2
                else:
                    x1 = y1 = x2 = y2 = ""
                    score = ""
                    box_cx = ""
                    box_cy = ""

                log_writer.writerow(
                    {
                        "time_s": f"{now - started:.3f}",
                        "fps": f"{fps:.2f}",
                        "status": status,
                        "source": source,
                        "current_confirmed": int(bool(current_confirmed)),
                        "tracking_active": int(bool(tracking_active)),
                        "holding": int(bool(holding)),
                        "confirmed": int(bool(confirmed)),
                        "accepted_count": len(detections),
                        "candidate_count": len(candidates),
                        "score": "" if score == "" else f"{score:.4f}",
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "box_cx": box_cx,
                        "box_cy": box_cy,
                        "error_x": f"{ptz.last_error_x:.4f}",
                        "error_y": f"{ptz.last_error_y:.4f}",
                        "pan_request": ptz.last_pan_request,
                        "tilt_request": ptz.last_tilt_request,
                        "pan_sent": "" if ptz.last_pan is None else ptz.last_pan,
                        "tilt_sent": "" if ptz.last_tilt is None else ptz.last_tilt,
                        "ptz_event": ptz_event,
                        "tracker_match": f"{tracker.last_match_score:.4f}",
                        "tracker_model": f"{tracker.last_model_score:.4f}",
                    }
                )

                last_log_at = now

            annotated = frame.copy()

            base.draw_overlay(
                annotated,
                visible_detections,
                candidates,
                confirmed,
                holding,
                fps,
                args.show_candidates,
            )
            
            if tracking_active:
                cv2.putText(
                    annotated,
                    f"TRACKING | match={tracker.last_match_score:.2f} model={tracker.last_model_score:.2f}",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            if ptz_busy:
                cv2.putText(
                    annotated,
                    "PTZ MOVING / SETTLING",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 180, 255),
                    2,
                    cv2.LINE_AA,
                )

            if args.http_preview:
                ok, encoded = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality],
                )
                if ok:
                    with base.LATEST_LOCK:
                        base.LATEST_JPEG = encoded.tobytes()

            if args.no_display:
                if now - last_print >= 1.0:
                    status = "DRONE DETECTED" if confirmed else "No drone"
                    if holding:
                        status = "DRONE HOLD"
                    if ptz_busy:
                        status = "PTZ MOVING/SETTLING"

                    best = max((score for *_box, score in visible_detections), default=0.0)

                    print(
                        f"fps {fps:.2f} | {status} | max={best:.2f} | "
                        f"accepted={len(detections)} | candidates={len(candidates)}",
                        flush=True,
                    )

                    last_print = now
            else:
                cv2.imshow("Axis AutoTrack Step", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            if args.duration > 0 and now - started >= args.duration:
                break

    finally:
        print("Parando PTZ e encerrando...", flush=True)
        ptz.stop(force=True, reset_pid=True)
        cap.release()

        if http_server is not None:
            http_server.shutdown()

        if log_file is not None:
            log_file.close()

        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
