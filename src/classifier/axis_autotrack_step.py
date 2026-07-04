from __future__ import annotations

import argparse
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2

import axis_contour_onnx as base


def new_subtractor():
    return cv2.createBackgroundSubtractorMOG2(
        history=120,
        varThreshold=24,
        detectShadows=False,
    )


class AxisPTZ:
    def __init__(
        self,
        camera_ip: str,
        min_speed: int,
        max_speed: int,
        step_seconds: float,
        settle_seconds: float,
        deadzone_x: float,
        deadzone_y: float,
        invert_pan: bool,
        invert_tilt: bool,
    ):
        self.url = f"http://{camera_ip}/axis-cgi/com/ptz.cgi"
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.step_seconds = step_seconds
        self.settle_seconds = settle_seconds
        self.deadzone_x = deadzone_x
        self.deadzone_y = deadzone_y
        self.invert_pan = invert_pan
        self.invert_tilt = invert_tilt

        self.moving_until = 0.0
        self.settling_until = 0.0

    def _request(self, pan: int, tilt: int) -> None:
        query = urllib.parse.urlencode(
            {"continuouspantiltmove": f"{pan},{tilt}"}
        )
        full_url = f"{self.url}?{query}"

        try:
            with urllib.request.urlopen(full_url, timeout=0.25) as response:
                response.read(1)
        except Exception as exc:
            print(f"[PTZ] Falha ao enviar comando: {exc}", flush=True)

    def stop(self) -> None:
        self._request(0, 0)

    def _speed_from_error(self, error: float, deadzone: float) -> int:
        abs_error = abs(error)

        if abs_error <= deadzone:
            return 0

        normalized = min((abs_error - deadzone) / max(1.0 - deadzone, 1e-6), 1.0)
        speed = self.min_speed + normalized * (self.max_speed - self.min_speed)

        return int(round(speed))

    def tick(self, now: float) -> str | None:
        if self.moving_until > 0 and now >= self.moving_until:
            self.stop()
            self.moving_until = 0.0
            self.settling_until = now + self.settle_seconds
            return "stopped"

        if self.settling_until > 0 and now >= self.settling_until:
            self.settling_until = 0.0
            return "ready"

        return None

    def is_busy(self, now: float) -> bool:
        return self.moving_until > 0 or self.settling_until > now

    def move_towards_box(
        self,
        detection: tuple[int, int, int, int, float],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> str | None:
        if self.is_busy(now):
            return None

        x1, y1, x2, y2, score = detection

        target_x = (x1 + x2) / 2
        target_y = (y1 + y2) / 2

        center_x = frame_width / 2
        center_y = frame_height / 2

        error_x = (target_x - center_x) / center_x
        error_y = (target_y - center_y) / center_y

        pan_speed = self._speed_from_error(error_x, self.deadzone_x)
        tilt_speed = self._speed_from_error(error_y, self.deadzone_y)

        if error_x < 0:
            pan_speed *= -1

        if error_y < 0:
            tilt_speed *= -1

        if self.invert_pan:
            pan_speed *= -1

        if self.invert_tilt:
            tilt_speed *= -1

        if pan_speed == 0 and tilt_speed == 0:
            self.stop()
            return "centered"

        self._request(pan_speed, tilt_speed)
        self.moving_until = now + self.step_seconds

        return (
            f"move pan={pan_speed} tilt={tilt_speed} "
            f"err_x={error_x:.2f} err_y={error_y:.2f} score={score:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--camera-ip", default="192.168.0.20")

    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--conf", default=0.95, type=float)
    parser.add_argument("--min-area", default=80, type=int)
    parser.add_argument("--max-candidates", default=5, type=int)
    parser.add_argument("--confirm-frames", default=2, type=int)
    parser.add_argument("--proposal-padding", default=0.35, type=float)
    parser.add_argument("--max-area-ratio", default=0.0, type=float)
    parser.add_argument("--dilate-iterations", default=2, type=int)

    parser.add_argument("--ptz-min-speed", default=8, type=int)
    parser.add_argument("--ptz-max-speed", default=22, type=int)
    parser.add_argument("--ptz-step-seconds", default=0.18, type=float)
    parser.add_argument("--ptz-settle-seconds", default=0.60, type=float)
    parser.add_argument("--deadzone-x", default=0.18, type=float)
    parser.add_argument("--deadzone-y", default=0.18, type=float)
    parser.add_argument("--invert-pan", action="store_true")
    parser.add_argument("--invert-tilt", action="store_true")

    parser.add_argument("--show-candidates", action="store_true")
    parser.add_argument("--hold-seconds", default=1.5, type=float)
    parser.add_argument("--duration", default=0.0, type=float)
    parser.add_argument("--http-preview", action="store_true")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", default=8080, type=int)
    parser.add_argument("--jpeg-quality", default=75, type=int)
    parser.add_argument("--no-display", action="store_true")

    args = parser.parse_args()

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
        step_seconds=args.ptz_step_seconds,
        settle_seconds=args.ptz_settle_seconds,
        deadzone_x=args.deadzone_x,
        deadzone_y=args.deadzone_y,
        invert_pan=args.invert_pan,
        invert_tilt=args.invert_tilt,
    )

    started = time.perf_counter()
    previous = started
    last_print = started
    fps = 0.0

    confirmed_frames = 0
    last_confirmed_at = 0.0
    last_confirmed_detections: list[tuple[int, int, int, int, float]] = []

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
            ptz_event = ptz.tick(now)

            if ptz_event == "stopped":
                subtractor = new_subtractor()
                confirmed_frames = 0
                last_confirmed_detections = []

            ptz_busy = ptz.is_busy(now)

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

            if current_confirmed:
                last_confirmed_at = now
                last_confirmed_detections = detections

            holding = (
                not current_confirmed
                and args.hold_seconds > 0
                and last_confirmed_detections
                and now - last_confirmed_at <= args.hold_seconds
            )

            confirmed = current_confirmed or holding

            visible_detections = (
                detections
                if current_confirmed
                else last_confirmed_detections
                if holding
                else []
            )

            if confirmed and visible_detections and not ptz_busy:
                best_detection = max(visible_detections, key=lambda item: item[4])
                event = ptz.move_towards_box(
                    best_detection,
                    frame.shape[1],
                    frame.shape[0],
                    now,
                )
                if event:
                    print(f"[PTZ] {event}", flush=True)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - previous, 1e-6))
            previous = now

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
        ptz.stop()
        cap.release()

        if http_server is not None:
            http_server.shutdown()

        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
