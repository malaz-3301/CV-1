import argparse
import csv
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median
import math
from time import perf_counter

from src.T3.word_search import load_words
from src.B1.alphabet import language_of_words


def parser():
    p = argparse.ArgumentParser(description="B1 Arabic Letters Support — isolated camera test")
    p.add_argument("--language", choices=("ar",), default="ar")
    p.add_argument("--source", default="0", help="Camera index, video file, or image folder")
    p.add_argument("--words", help="Text file with one requested word per line")
    p.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--opencv-threads", type=int, default=2,
                   help="OpenCV worker threads (0 keeps the library default)")
    p.add_argument("--list-cameras", action="store_true", help="Probe camera indices without starting recognition")
    p.add_argument("--camera-count", type=int, default=8, help="Number of indices to probe")
    p.add_argument("--preview-camera", type=int, help="Preview a camera index without recognition")
    p.add_argument("--mirror", action="store_true", help="Mirror camera display only")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--normalize-lighting", action="store_true")
    p.add_argument("--metrics", type=Path, help="CSV output path; default timestamped under outputs/B1")
    p.add_argument("--duration", type=float, default=0, help="Stop after this many wall-clock seconds (0 = unlimited)")
    p.add_argument("--max-frames", type=int, default=0, help="Optional test limit")
    p.add_argument("--no-display", action="store_true", help="Headless diagnostic only")
    return p


def run(args):
    import cv2 as cv
    if args.opencv_threads:
        cv.setNumThreads(args.opencv_threads)
    from src.T1.video_source import VideoSource
    from src.T5.integration import ARPipeline
    from src.T5.status_bar import draw_status
    from .cameras import camera_backend

    words = load_words(args.words)
    if not words:
        raise ValueError("Words file is empty")
    if language_of_words(words) != args.language:
        raise ValueError("Words do not match --language")
    source = int(args.source) if args.source.isdigit() else args.source
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = Path("outputs/B1" if args.language == "ar" else "outputs/t5")
    metrics = args.metrics or output_dir/f"live_{stamp}.csv"
    metrics.parent.mkdir(parents=True,exist_ok=True)
    fps_window = deque(maxlen=30)
    all_fps = []
    rolling_fps = []
    benchmark_start = None
    mirror, debug = args.mirror,args.debug
    paused = False
    frame = result = None
    loop_count = 0
    source_obj = VideoSource(source,camera_backend=camera_backend(args.camera_backend),camera_size=(args.width,args.height))
    pipeline = None
    try:
        pipeline = ARPipeline(words,normalize_lighting=args.normalize_lighting)
        print("Q/ESC: exit | R: reset | D: debug | M: mirror | SPACE: pause | S: snapshot")
        print("B1 version: V3.2")
        print("Metrics:", metrics)
        print("Capture backend:", source_obj.backend_name)
        print("OpenCV threads:", cv.getNumThreads())
        from src.B1.recognition import _matrix_backend
        print("Arabic matrix product:", _matrix_backend())
        fields = ["frame","version","width","height","session","state","ar_status","fps",
                  "processing_ms","t4_ms","capture_ms","display_ms","grid_rows","grid_columns","min_cell_px","full_detection","tracking_good","tracked_count",
                  "inlier_ratio","lk_reprojection_px","ncc_agreement","occlusion_ratio",
                  "smoothing_corner_delta_px","overlay_builds","redetection",
                  "tracking_reason","blur_score","motion_score","frame_stable","recognition_status",
                  "recognition_submitted","recognition_accepted","search_status","known_cells",
                  "worker_median_ms","periodic_anchor_check","drift_check","drift_corner_error_px",
                  "vote_count","consensus_known_cells","stability_count","vote_resume",
                  "recovery_status","fast_recovery_ms","recovery_prepare_ms","overlay_build_ms","partial_known_cells","partial_found_words",
                  "rendered_found_words","rendered_word_names","reading_grid","partial_grid","resolved_grid"]
        with metrics.open("w",newline="",encoding="utf-8") as file:
            writer=csv.DictWriter(file,fieldnames=fields)
            writer.writeheader()
            if not args.no_display:
                cv.namedWindow("AR Word Search",cv.WINDOW_NORMAL)
            while True:
                begin=perf_counter()
                if benchmark_start is None: benchmark_start = begin
                if args.duration and begin-benchmark_start >= args.duration: break
                capture_ms=0.0
                if not paused:
                    capture_start=perf_counter()
                    ok,frame=source_obj.read()
                    capture_ms=(perf_counter()-capture_start)*1000
                    if not ok or frame is None:
                        break
                    result=pipeline.update(frame)
                    loop_count+=1
                if result is None:
                    break
                fps=median(fps_window) if fps_window else 0.
                display_start=perf_counter()
                if not args.no_display:
                    view=draw_status(result,words,fps,mirror=mirror,debug=debug,paused=paused)
                    cv.imshow("AR Word Search",view)
                    key=cv.waitKey(1 if source_obj.source_type!="images" else 150)&255
                else:
                    key=255
                display_ms=(perf_counter()-display_start)*1000
                elapsed=perf_counter()-begin
                if not paused:
                    measured=1/max(elapsed,1e-6)
                    fps_window.append(measured)
                    all_fps.append(measured)
                    if len(fps_window)==fps_window.maxlen: rolling_fps.append(median(fps_window))
                    out=result.output
                    tracking=pipeline.runtime.tracker.last_result or {}
                    reading=getattr(out,"reading_matrix",None)
                    worker_times=pipeline.runtime.async_reader.worker_times
                    partial = out.partial_solution
                    writer.writerow(dict(frame=loop_count,version="V3.2",width=frame.shape[1],height=frame.shape[0],
                        session=out.session_id,state=out.state,ar_status=result.status,
                        fps=round(measured,3),processing_ms=round(result.processing_ms,3),
                        t4_ms=round(out.processing_ms,3),capture_ms=round(capture_ms,3),display_ms=round(display_ms,3),
                        grid_rows=None if out.geometry is None else out.geometry['grid_rows'],
                        grid_columns=None if out.geometry is None else out.geometry['grid_columns'],
                        min_cell_px=tracking.get('min_cell_size'),full_detection=int(out.full_detection),
                        tracking_good=int(out.tracking_good),tracked_count=tracking.get("tracked_count"),
                        inlier_ratio=tracking.get("inlier_ratio"),
                        lk_reprojection_px=tracking.get("reprojection_error"),
                        ncc_agreement=result.identity,occlusion_ratio=result.occlusion,
                        smoothing_corner_delta_px=result.pose_delta_px,
                        overlay_builds=result.overlay_builds,redetection=int(result.redetected),
                        tracking_reason=tracking.get("reason"),blur_score=tracking.get("blur_score"),
                        motion_score=tracking.get("motion_score"),frame_stable=int(out.frame_stable),
                        recognition_status=out.recognition_status,
                        recognition_submitted=int(out.recognition_submitted),
                        recognition_accepted=int(out.recognition_accepted),search_status=out.search_status,
                        known_cells=None if reading is None else int((reading!="?").sum()),
                        worker_median_ms=round(median(worker_times[-30:]),3) if worker_times else None,
                        periodic_anchor_check=int(out.periodic_anchor_check),
                        drift_check=tracking.get("drift_check"),drift_corner_error_px=tracking.get("drift_corner_error_px"),
                        vote_count=out.vote_count,consensus_known_cells=out.consensus_known_cells,
                        stability_count=out.stability_count,vote_resume=out.vote_resume,
                        recovery_status=result.recovery_status,fast_recovery_ms=result.recovery_ms,
                        recovery_prepare_ms=result.recovery_prepare_ms,overlay_build_ms=result.overlay_build_ms,
                        partial_known_cells=None if partial is None else partial["confirmed_cells"],
                        partial_found_words=None if partial is None else partial["found_words"],
                        rendered_found_words=sum(w.match_count > 0 for w in result.words),
                        rendered_word_names=" ".join(w.word for w in result.words if w.match_count > 0),
                        reading_grid=None if reading is None else "/".join("".join(row) for row in reading),
                        partial_grid=None if partial is None else "/".join("".join(row) for row in partial["matrix"]),
                        resolved_grid=None if out.matrix is None else "/".join("".join(row) for row in out.matrix)))
                if key in (ord("q"),27): break
                if key==ord("r"):
                    pipeline.reset()
                    result=None
                    paused=False
                    fps_window.clear()
                if key==ord("d"): debug=not debug
                if key==ord("m"): mirror=not mirror
                if key==32:
                    paused=not paused
                    if not paused:
                        pipeline.reset()
                        fps_window.clear()
                if key==ord("s"):
                    output_dir.mkdir(parents=True,exist_ok=True)
                    snapshot=output_dir/f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    cv.imwrite(str(snapshot),frame)
                    print("Saved original frame:",snapshot)
                if args.max_frames and loop_count>=args.max_frames: break
        if all_fps:
            stats=pipeline.runtime.get_statistics()
            wall_seconds = perf_counter()-benchmark_start
            print(f"Wall-clock throughput (including CSV and pauses): {loop_count/max(wall_seconds,1e-6):.2f} FPS")
            print(f"Median loop FPS: {median(all_fps):.2f}; frames: {loop_count}")
            print(f"Minimum FPS: {min(all_fps):.2f}; frames below 15 FPS: {sum(f<15 for f in all_fps)}/{len(all_fps)}")
            if rolling_fps: print(f"Minimum rolling median (30 frames): {min(rolling_fps):.2f}")
            print("Median FPS criterion:", "PASS" if median(all_fps)>=15 else "FAIL")
            print("Strict no-dip criterion:", "PASS" if min(all_fps)>=15 else "FAIL")
            print(f"T4 full detection rate: {stats['full_detection_rate']:.1%}; AR overlay builds: {pipeline.builder.build_count}")
            print("AR quality redetections / resets:",pipeline.redetection_count)
    finally:
        source_obj.release()
        if pipeline is not None: pipeline.close()
        if not args.no_display: cv.destroyAllWindows()


def main():
    args=parser().parse_args()
    if args.opencv_threads < 0:
        raise SystemExit("--opencv-threads must be nonnegative")
    if args.duration < 0 or not math.isfinite(args.duration):
        raise SystemExit("--duration must be finite and nonnegative")
    if args.max_frames<0:
        raise SystemExit("--max-frames must be nonnegative")
    if min(args.width, args.height, args.camera_count) <= 0:
        raise SystemExit("Camera width, height and count must be positive")
    try:
        if args.list_cameras:
            from .cameras import list_cameras

            choices = list_cameras(args.camera_backend, args.camera_count, (args.width, args.height))
            for index, backend, width, height in choices:
                print(f"Index {index}: {backend}, {width}x{height}")
            if not choices:
                print("No readable cameras. Check Camo Studio and camera permissions.")
            return
        if args.preview_camera is not None:
            from .cameras import preview_camera

            preview_camera(args.preview_camera, args.camera_backend, (args.width, args.height))
            return
        if not args.words:
            raise ValueError("--words is required when running the solver")
        run(args)
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        raise SystemExit(str(error)) from error


if __name__=="__main__":
    main()
