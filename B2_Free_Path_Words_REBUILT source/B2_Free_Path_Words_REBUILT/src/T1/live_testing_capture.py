import csv
from datetime import datetime
from pathlib import Path

import cv2

if __package__:
    from .video_source import VideoSource
    from .live_loop import draw_lines
else:
    from video_source import VideoSource
    from live_loop import draw_lines


TEST_SCENARIOS = [
    ('1', 'T01', 'baseline_front', 'approximately 0 degrees', 'normal', 'uniform'),
    ('2', 'T02', 'clockwise_10', 'approximately 10 degrees clockwise', 'normal', 'uniform'),
    ('3', 'T03', 'counterclockwise_10', 'approximately 10 degrees counterclockwise', 'normal', 'uniform'),
    ('4', 'T04', 'clockwise_20', 'approximately 20 degrees clockwise', 'normal', 'uniform'),
    ('5', 'T05', 'counterclockwise_20', 'approximately 20 degrees counterclockwise', 'normal', 'uniform'),
    ('6', 'T06', 'far_distance', 'approximately 0 degrees', 'farther than baseline', 'uniform'),
    ('7', 'T07', 'near_distance', 'approximately 0 degrees', 'closer than baseline', 'uniform'),
    ('8', 'T08', 'left_shadow', 'approximately 0 degrees', 'normal', 'slight shadow from left'),
    ('9', 'T09', 'right_shadow', 'approximately 0 degrees', 'normal', 'slight shadow from right'),
    ('0', 'T10', 'low_light', 'approximately 0 degrees', 'normal', 'reduced ambient light'),
]
TEST_SCENARIOS = [
    dict(zip(("key", "id", "name", "rotation", "distance", "lighting"), row))
    for row in TEST_SCENARIOS
]


def run_live_testing_capture(project_root, camera_index=1, target_size=(1280, 720)):
    project_root = Path(project_root)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_dir = project_root / "data" / "snapshots" / "live_testing" / f"run_{run_id}"
    report_path = project_root / "reports" / f"live_testing_{run_id}.csv"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    scenarios = {item["key"]: item for item in TEST_SCENARIOS}
    captured, metadata = {}, []
    window_name = "T1 - Live Testing Capture"
    white, green, yellow = (255, 255, 255), (0, 255, 0), (0, 255, 255)
    camera = VideoSource(camera_index, camera_size=target_size)
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while len(captured) < len(scenarios):
            ok, frame = camera.read()
            if not ok or frame is None:
                break
            height, width = frame.shape[:2]
            upcoming = next(s for s in TEST_SCENARIOS if s["id"] not in captured)
            display = draw_lines(frame, [
                (f"Resolution: {width}x{height}", green),
                (f"Captured: {len(captured)}/{len(scenarios)}", yellow),
                (f"Next: {upcoming['id']} - {upcoming['name']}", white),
                ("Press 1-9 or 0 to capture | Q to exit", white),
            ])
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 255
            if key in (ord("q"), ord("Q"), 27):
                break
            scenario = scenarios.get(chr(key))
            if scenario is None or scenario["id"] in captured:
                continue
            scenario_id = scenario["id"]
            filename = f"{scenario_id}_{scenario['name']}.jpg"
            path = snapshot_dir / filename
            if not cv2.imwrite(str(path), frame):
                print(f"Failed to save {scenario_id}.")
                continue
            captured[scenario_id] = path
            metadata.append({
                "snapshot_id": scenario_id,
                "filename": filename,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
                "rotation": scenario["rotation"],
                "distance": scenario["distance"],
                "lighting": scenario["lighting"],
                "width": width,
                "height": height,
                "camera_index": camera_index,
                "backend": camera.backend_name,
                "image_path": str(path),
            })
            print(f"Saved {scenario_id}: {filename}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if metadata:
            with report_path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=list(metadata[0]))
                writer.writeheader()
                writer.writerows(metadata)

    return {
        "captured": len(captured),
        "missing": [s["id"] for s in TEST_SCENARIOS if s["id"] not in captured],
        "snapshot_dir": snapshot_dir,
        "report_path": report_path,
        "metadata": metadata,
    }
