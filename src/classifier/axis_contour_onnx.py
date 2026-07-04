#!/usr/bin/env python3
"""Raspberry Pi webcam detection using OpenCV contours and an ONNX classifier."""

from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

path = Path("axis_contour_onnx.py")
text = path.read_text()

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LATEST_JPEG: bytes | None = None
LATEST_LOCK = threading.Lock()


def load_labels(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def softmax(logits: np.ndarray) -> np.ndarray:
    values = logits.astype(np.float32).reshape(-1)
    values -= values.max()
    exp = np.exp(values)
    return exp / np.maximum(exp.sum(), 1e-9)


def preprocess(crop: np.ndarray, image_size: int) -> np.ndarray:
    resized = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def classify_crop(net, crop: np.ndarray, image_size: int, drone_index: int) -> float:
    net.setInput(preprocess(crop, image_size))
    logits = net.forward()
    probabilities = softmax(logits)
    return float(probabilities[drone_index])


def propose_boxes(
    frame: np.ndarray,
    subtractor,
    min_area: int,
    max_candidates: int,
    proposal_padding: float,
    max_area_ratio: float,
    dilate_iterations: int,
) -> list[tuple[int, int, int, int]]:
    mask = subtractor.apply(frame)
    mask = cv2.medianBlur(mask, 5)
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    if dilate_iterations > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    frame_area = frame.shape[0] * frame.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        if max_area_ratio > 0 and area / max(frame_area, 1) > max_area_ratio:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if width < 6 or height < 6:
            continue
        pad = max(3, int(max(width, height) * proposal_padding))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + width + pad)
        y2 = min(frame.shape[0], y + height + pad)
        boxes.append((x1, y1, x2, y2))
    boxes.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    return boxes[:max_candidates]


def draw_overlay(
    frame: np.ndarray,
    detections: list[tuple[int, int, int, int, float]],
    candidates: list[tuple[int, int, int, int, float]],
    confirmed: bool,
    holding: bool,
    fps: float,
    show_candidates: bool,
) -> None:
    color = (0, 255, 0) if confirmed else (0, 180, 255)
    if show_candidates:
        for x1, y1, x2, y2, score in candidates:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 1)
            cv2.putText(
                frame,
                f"candidate {score:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )
    confirmed_detections = detections if confirmed else []
    for x1, y1, x2, y2, score in confirmed_detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Drone {score:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    status = "DRONE HOLD" if holding else "DRONE DETECTED" if confirmed else "No drone"
    cv2.putText(frame, f"{status} | {fps:.1f} FPS", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


class MjpegHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path not in {"/", "/stream.mjpg"}:
            self.send_error(404)
            return
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<html><head><title>Lite Drone ONNX</title></head>"
                b"<body style='margin:0;background:#111;text-align:center'>"
                b"<img src='/stream.mjpg' style='max-width:100vw;max-height:100vh'>"
                b"</body></html>"
            )
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        while True:
            with LATEST_LOCK:
                frame = LATEST_JPEG
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                break


def start_http_preview(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), MjpegHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--width", default=640, type=int)
    parser.add_argument("--height", default=480, type=int)
    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--conf", default=0.70, type=float)
    parser.add_argument("--min-area", default=80, type=int)
    parser.add_argument("--max-candidates", default=5, type=int)
    parser.add_argument("--confirm-frames", default=2, type=int)
    parser.add_argument("--proposal-padding", default=0.35, type=float)
    parser.add_argument("--max-area-ratio", default=0.0, type=float)
    parser.add_argument("--dilate-iterations", default=2, type=int)
    parser.add_argument("--show-candidates", action="store_true")
    parser.add_argument("--hold-seconds", default=0.0, type=float, help="Keep the last confirmed box visible briefly.")
    parser.add_argument("--duration", default=0.0, type=float)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--http-preview", action="store_true", help="Serve annotated frames as MJPEG in a browser.")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", default=8080, type=int)
    parser.add_argument("--jpeg-quality", default=75, type=int)
    args = parser.parse_args()

    labels = load_labels(args.labels)
    if "drone" not in labels:
        raise SystemExit(f"Label file must contain 'drone'. Found: {labels}")
    drone_index = labels.index("drone")

    net = cv2.dnn.readNetFromONNX(str(args.model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    camera_source = int(args.camera) if str(args.camera).isdigit() else str(args.camera)
    cap = cv2.VideoCapture(camera_source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera source {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=24, detectShadows=False)
    started = time.perf_counter()
    previous = started
    last_print = started
    fps = 0.0
    confirmed_frames = 0
    last_confirmed_at = 0.0
    last_confirmed_detections: list[tuple[int, int, int, int, float]] = []
    http_server = None
    if args.http_preview:
        http_server = start_http_preview(args.http_host, args.http_port)
        print(f"HTTP preview: http://{args.http_host}:{args.http_port}", flush=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        candidates: list[tuple[int, int, int, int, float]] = []
        detections: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2 in propose_boxes(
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
            score = classify_crop(net, crop, args.image_size, drone_index)
            candidates.append((x1, y1, x2, y2, score))
            if score >= args.conf:
                detections.append((x1, y1, x2, y2, score))

        now = time.perf_counter()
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
        visible_detections = detections if current_confirmed else last_confirmed_detections if holding else []
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - previous, 1e-6))
        previous = now

        annotated = None
        if args.http_preview or not args.no_display:
            annotated = frame.copy()
            draw_overlay(annotated, visible_detections, candidates, confirmed, holding, fps, args.show_candidates)

        if args.http_preview and annotated is not None:
            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
            if ok:
                with LATEST_LOCK:
                    global LATEST_JPEG
                    LATEST_JPEG = encoded.tobytes()

        if args.no_display:
            if now - last_print >= 1.0:
                status = "DRONE DETECTED" if confirmed else "No drone"
                if holding:
                    status = "DRONE HOLD"
                best = max((score for *_box, score in visible_detections), default=0.0)
                print(
                    f"fps {fps:.2f} | {status} | max={best:.2f} | "
                    f"accepted={len(detections)} | candidates={len(candidates)}",
                    flush=True,
                )
                last_print = now
        else:
            cv2.imshow("Lite drone ONNX", annotated if annotated is not None else frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

        if args.duration > 0 and now - started >= args.duration:
            break

    cap.release()
    if http_server is not None:
        http_server.shutdown()
    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
