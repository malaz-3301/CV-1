from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2


def prepare_detection_frame(frame, max_width=640):
    if max_width <= 0:
        raise ValueError("max_width must be positive.")
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame.copy()
    return cv2.resize(frame, (max_width, max(1, round(height * max_width / width))),
                      interpolation=cv2.INTER_AREA)


def draw_lines(frame, lines):
    display = frame.copy()
    for index, (text, color) in enumerate(lines):
        cv2.putText(display, text, (20, 35 + index * 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2)
    return display


def run_live_loop(video_source, snapshot_dir, detection_max_width=640,
                  image_delay_ms=150, fps_window=30,
                  window_name="AR Word Search - T1 Live Loop"):
    if not video_source.isOpened():
        raise RuntimeError("Video source is not open.")
    if detection_max_width <= 0 or fps_window < 2:
        raise ValueError("Invalid detection width or FPS window.")

    snapshot_dir = Path(snapshot_dir)
    snapshot_paths = []
    timestamps = deque(maxlen=fps_window)
    fps_samples = []
    frame_count = 0
    paused = False
    capture_ms = downscale_ms = display_ms = total_ms = rolling_fps = 0.0
    start = perf_counter()
    white, green, yellow = (255, 255, 255), (0, 255, 0), (0, 255, 255)

    try:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while True:
            iteration = perf_counter()
            if not paused:
                ok, frame = video_source.read()
                capture_ms = (perf_counter() - iteration) * 1000
                if not ok or frame is None:
                    break
                downscale_start = perf_counter()
                detection_frame = prepare_detection_frame(frame, detection_max_width)
                downscale_ms = (perf_counter() - downscale_start) * 1000
                frame_count += 1
                now = perf_counter()
                if timestamps and now > timestamps[-1]:
                    fps_samples.append(1 / (now - timestamps[-1]))
                timestamps.append(now)
                if len(timestamps) > 1 and now > timestamps[0]:
                    rolling_fps = (len(timestamps) - 1) / (now - timestamps[0])

            height, width = frame.shape[:2]
            display = draw_lines(frame, [
                (f"Resolution: {width}x{height}", white),
                (f"FPS: {rolling_fps:.2f}", yellow),
                ("Status: PAUSED" if paused else "Status: RUNNING",
                 (0, 165, 255) if paused else green),
                (f"Capture: {capture_ms:.2f} ms", white),
                (f"Downscale: {downscale_ms:.2f} ms", white),
                (f"Display: {display_ms:.2f} ms", white),
                (f"Total Loop: {total_ms:.2f} ms", white),
                (f"Frames: {frame_count}", white),
            ])
            display_start = perf_counter()
            cv2.imshow(window_name, display)
            delay = 30 if paused else image_delay_ms if video_source.source_type == "images" else 1
            key = cv2.waitKey(delay) & 255
            display_ms = (perf_counter() - display_start) * 1000
            total_ms = (perf_counter() - iteration) * 1000

            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32:
                paused = not paused
                if not paused:
                    timestamps.clear()
                    rolling_fps = 0.0
            if key in (ord("s"), ord("S")):
                path = snapshot_dir / f"snapshot_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
                if cv2.imwrite(str(path), frame):
                    snapshot_paths.append(path)
                    print(f"Snapshot saved: {path.name}")
                else:
                    print("Failed to save snapshot.")
    finally:
        video_source.release()
        cv2.destroyAllWindows()

    elapsed = perf_counter() - start
    return {
        "frames_processed": frame_count,
        "snapshots_saved": len(snapshot_paths),
        "snapshot_paths": snapshot_paths,
        "elapsed_seconds": round(elapsed, 2),
        "average_fps": round(frame_count / elapsed if elapsed else 0.0, 2),
        "median_fps": round(median(fps_samples) if fps_samples else 0.0, 2),
        "fps_measurements": len(fps_samples),
        "camera_released": not video_source.isOpened(),
    }
