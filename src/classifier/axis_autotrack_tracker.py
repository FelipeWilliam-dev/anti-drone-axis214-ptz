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

    parser.add_argument("--tracker-min-score", default=0.45, type=float)
    parser.add_argument("--tracker-search-scale", default=3.0, type=float)
    parser.add_argument("--tracker-update-rate", default=0.08, type=float)
    parser.add_argument("--tracker-revalidate-seconds", default=0.8, type=float)
    parser.add_argument("--tracker-revalidate-conf", default=0.75, type=float)
    parser.add_argument("--tracker-max-misses", default=4, type=int)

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
                            tracker_misses += 1

                        if tracker_misses > args.tracker_max_misses:
                            print("[TRACKER] alvo perdido; resetando tracker", flush=True)
                            tracker.reset()
                            tracked_detection = None
                            tracking_active = False

            holding = (
                not current_confirmed
                and not tracking_active
                and args.hold_seconds > 0
                and last_confirmed_detections
                and now - last_confirmed_at <= args.hold_seconds
            )

            confirmed = current_confirmed or tracking_active or holding

            visible_detections = (
                detections
                if current_confirmed
                else [tracked_detection]
                if tracking_active and tracked_detection is not None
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
        ptz.stop()
        cap.release()

        if http_server is not None:
            http_server.shutdown()

        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
