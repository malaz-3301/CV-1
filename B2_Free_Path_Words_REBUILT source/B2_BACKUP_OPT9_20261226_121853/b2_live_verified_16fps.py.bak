from time import perf_counter
from collections import deque
import numpy as np
from pathlib import Path
import cv2

from b2_engine.live_runtime import create_b2_runtime
from b2_engine.path_selector import B2PathSelector
from src.T5.integration import ARPipeline

def load_words():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--words", required=True)
    args = parser.parse_args()

    path = Path(args.words)
    if not path.is_file():
        parser.error(f"Words file not found: {path}")

    words = [
        line.strip().upper()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if not words:
        parser.error("Words file is empty")

    return words


WORDS = None

CAMERA_SOURCE = 1

def main():
    global WORDS
    WORDS = load_words()
    print(f"Loaded {len(WORDS)} words")
    runtime = create_b2_runtime(WORDS)
    pipeline = ARPipeline(WORDS, runtime=runtime, backend="opencv")
    pipeline.b2_selector = B2PathSelector(WORDS)
    camera = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)

    last_signature = None
    cached_diagnostics = []
    last_diag_print = float("-inf")
    frame_times = deque(maxlen=30)
    last_fps_print = perf_counter()

    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open Camo camera source 1")

        print("B2 LIVE started")
        print("Press Q to quit")
        print("Press N to cycle alternative paths")

        while True:
            # STAGE_TIMING_V2
            capture_start = perf_counter()
            ok, frame = camera.read()
            capture_ms = (perf_counter() - capture_start) * 1000
            if not ok:
                print("Camera frame unavailable")
                break

            pipeline_start = perf_counter()
            result = pipeline.update(frame)
            pipeline_ms = (perf_counter() - pipeline_start) * 1000

            t4_ms = result.output.processing_ms

            tracker_result = runtime.tracker.last_result or {}
            tracking_ms = tracker_result.get("processing_ms", 0.0)

            t4_other_ms = max(0.0, t4_ms - tracking_ms)
            t5_ms = max(0.0, pipeline_ms - t4_ms)

            matrix = result.output.matrix
            now = perf_counter()

            if matrix is not None and result.output.solution_valid:

                signature = (
                    result.output.session_id,
                    tuple("".join(row) for row in matrix)
                )

                if signature != last_signature:
                    from b2_engine.search import search_free_paths

                    paths_by_word = search_free_paths(matrix, WORDS)
                    last_signature = signature
                    cached_diagnostics = []

                    for word, paths in paths_by_word.items():
                        turning = 0

                        for path in paths:
                            steps = [
                                (b[0] - a[0], b[1] - a[1])
                                for a, b in zip(path, path[1:])
                            ]

                            if len(set(steps)) > 1:
                                turning += 1

                        cached_diagnostics.append(
                            f"{word}: total={len(paths)}, "
                            f"turning={turning}, "
                            f"straight={len(paths) - turning}"
                        )

                    last_diag_print = float("-inf")

                if now - last_diag_print >= 5.0:
                    print("\n--- B2 LIVE PATH DIAGNOSTICS ---")
                    print("\n".join(cached_diagnostics))
                    last_diag_print = now

            else:
                last_signature = None
                cached_diagnostics = []

            view = result.image.copy()

            # FPS_AND_GRID_BOUNDARY
            now = perf_counter()
            frame_times.append(now)

            fps = 0.0
            if len(frame_times) > 1:
                elapsed = frame_times[-1] - frame_times[0]
                if elapsed > 0:
                    fps = (len(frame_times) - 1) / elapsed

            cv2.putText(
                view, f"FPS: {fps:.1f}", (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0, 255, 0), 2
            )

            if now - last_fps_print >= 1.0:
                print(
                    f"FPS: {fps:.1f} | "
                    f"Camera: {capture_ms:.1f} ms | "
                    f"Tracking: {tracking_ms:.1f} ms | "
                    f"T4 Other: {t4_other_ms:.1f} ms | "
                    f"T5: {t5_ms:.1f} ms | "
                    f"Pipeline: {pipeline_ms:.1f} ms | "
                    f"State: {result.output.state}"
                )
                last_fps_print = now

            out = result.output
            geometry = out.geometry

            if out.geometry_valid and geometry is not None:
                corners = geometry.get("corners")

                if corners is None:
                    corners = geometry.get("source_points")

                if corners is not None:
                    corners = np.asarray(corners, dtype=float)

                    if corners.shape == (4, 2) and np.isfinite(corners).all():
                        points = np.rint(corners).astype(np.int32)

                        cv2.polylines(
                            view, [points], True,
                            (0, 255, 0), 2, cv2.LINE_AA
                        )

                        for x, y in points:
                            cv2.circle(
                                view, (int(x), int(y)),
                                5, (0, 255, 0), -1
                            )

                        cv2.putText(
                            view, "GRID DETECTED",
                            (12, 88),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2
                        )


            cv2.putText(
                view,
                f"B2 | AR: {result.status} | T4: {result.output.state}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.putText(
                view,
                "N: Next path | Q: Quit",
                (12, 118),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2
            )

            cv2.imshow("B2 Free-Path Words LIVE", view)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("n"), ord("N")):
                if pipeline.b2_can_cycle:
                    changed = pipeline.b2_selector.advance()

                    if changed:
                        print("NEXT PATH: " + " | ".join(changed))
                    else:
                        print("No alternative paths available.")
                else:
                    print("Wait for a verified grid.")

    finally:
        camera.release()
        pipeline.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
