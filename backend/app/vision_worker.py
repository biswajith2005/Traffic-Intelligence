"""Process one registered clip in a fresh interpreter with its own output directory."""
import csv
import hashlib
import json
import os
import runpy
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
JOB = Path.cwd()
if JOB.parent != (ROOT / "outputs/vision_jobs").resolve() or not (JOB / "request.json").is_file():
    raise RuntimeError("Worker requires an isolated job directory")
OUT = JOB / "outputs"
OUT.mkdir()
sys.path[:0] = [str(ROOT / "backend/.vision"), str(ROOT)]
os.environ.update(YOLO_CONFIG_DIR=str(JOB), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
                  MPLCONFIGDIR=str(JOB / "matplotlib"))

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

from backend.app.vision import (CLASSES, ROAD_HASH, WEIGHTS, WEIGHT_HASH, CameraObservation,
                                VideoRequest, registry, video_path)
from src import estimate_queue_length_deduplicated as queues
from src import estimate_vehicle_speed as speeds


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def region(request, width, height):
    if request.roi:
        r = request.roi
        x, y = width / 100, height / 100
        left, top = round(r.left * x), round(r.top * y)
        right, bottom = round(r.right * x) - 1, round(r.bottom * y) - 1
        points = [(left, top), (right, top), (right, bottom), (left, bottom)]
        line = (top + bottom) // 2
    elif request.camera_id == "Road_01":
        # Outer boundary of Member 1's two adjoining road polygons.
        points = [(0,42), (390,38), (890,0), (1280,255), (1280,720), (0,720)]
        left, right, line = 0, width - 1, 450
    else:
        left, right, line = 0, width - 1, height // 2
        points = [(0,0), (right,0), (right,height-1), (0,height-1)]
    polygon = np.array(points, np.int32)
    mask = np.zeros((height,width), np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return polygon, mask, left, right, line


def progress(value):
    temp = JOB / "progress.tmp"
    temp.write_text(str(value), encoding="ascii")
    temp.replace(JOB / "progress")


def track(request, source, path):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    w, h = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (not video.isOpened() or (w,h) != (source.width,source.height)
            or abs(fps-source.fps) > .02 or request.start_frame + request.frame_count > source.decodable_frames):
        raise ValueError("Source dimensions, timing or clip range do not match the registry")
    if not all(video.grab() for _ in range(request.start_frame)):
        raise ValueError("Cannot seek to requested frame")
    polygon, road, left, right, line = region(request, w, h)
    area = cv2.countNonZero(road)
    model = YOLO(str(ROOT / WEIGHTS))
    previous, crossed = {}, set()
    crossings = dict.fromkeys(CLASSES.values(), 0)
    features, tracks = [], []
    writer = imageio_ffmpeg.write_frames(str(JOB / "annotated.mp4"), (w,h), fps=fps,
        codec="libx264", pix_fmt_in="bgr24", pix_fmt_out="yuv420p", macro_block_size=1,
        output_params=["-preset","veryfast","-threads","2","-movflags","+faststart"])
    writer.send(None)
    try:
        for offset in range(request.frame_count):
            ok, frame = video.read()
            if not ok:
                raise ValueError("Video ended before the requested frame count")
            index = request.start_frame + offset
            seconds = round(index / fps, 3)
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(CLASSES),
                                 device="cpu", conf=0.25, verbose=False)[0]
            counts = dict.fromkeys(CLASSES.values(), 0)
            occupied = np.zeros_like(road)
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                for xyxy, cls, identity in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.id.tolist()):
                    x1, y1, x2, y2 = map(int, xyxy)
                    center = ((x1+x2)/2, (y1+y2)/2)
                    if cv2.pointPolygonTest(polygon, center, False) < 0:
                        continue
                    kind, vehicle = CLASSES[int(cls)], int(identity)
                    counts[kind] += 1
                    cv2.rectangle(occupied, (x1,y1), (x2,y2), 255, -1)
                    tracks.append(dict(frame=index, time_seconds=seconds, vehicle_id=vehicle,
                                       vehicle_type=kind.title(), center_x=int(center[0]), bottom_y=y2))
                    old = previous.get(vehicle, y2)
                    if vehicle not in crossed and (old < line <= y2 or old > line >= y2):
                        crossed.add(vehicle)
                        crossings[kind] += 1
                    previous[vehicle] = y2
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (204,174,70), 2)
                    cv2.putText(frame, f"{kind} {vehicle}", (x1,max(12,y1-3)),
                                cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv2.LINE_AA)
            occupancy = round(cv2.countNonZero(cv2.bitwise_and(occupied, road)) * 100 / area, 2)
            features.append(dict(Frame=index, Time_Seconds=seconds, **counts, Total_Vehicles=sum(counts.values()),
                                 Vehicle_Occupancy_Percent=occupancy, Cumulative_Crossings=len(crossed)))
            cv2.polylines(frame, [polygon], True, (240,240,240), 2)
            cv2.line(frame, (left,line), (right,line), (60,180,255), 2)
            cv2.putText(frame, f"{source.camera_id}  {seconds:.2f}s  N={sum(counts.values())}",
                        (6,20), cv2.FONT_HERSHEY_SIMPLEX, .5, (240,255,255), 1, cv2.LINE_AA)
            writer.send(frame.tobytes())
            if offset % 5 == 0 or offset + 1 == request.frame_count:
                progress(offset + 1)
    finally:
        writer.close()
        video.release()
    check = cv2.VideoCapture(str(JOB / "annotated.mp4"))
    try:
        if not check.read()[0] or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != request.frame_count:
            raise RuntimeError("Annotated video could not be verified")
    finally:
        check.release()
    return fps, features, tracks, crossings


def write_rows(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def motion(tracks, compensated, enable_queue):
    if not tracks:
        return [], None
    write_rows("vehicle_position_history.csv", tracks)
    if compensated:
        speeds.POSITION_FILE = OUT / "vehicle_position_history.csv"
        speeds.CAMERA_TIMES, speeds.CAMERA_X, speeds.CAMERA_Y, speeds.CAMERA_SEGMENTS = speeds.load_camera_motion()
        vehicles = speeds.load_vehicle_positions()
    else:
        vehicles = defaultdict(list)
        for row in tracks:
            vehicles[row["vehicle_type"], row["vehicle_id"]].append(dict(
                time=row["time_seconds"], x=row["center_x"], y=row["bottom_y"], camera_segment=0))
    records, _ = speeds.estimate_speeds(vehicles)
    if not records:
        return [], None
    write_rows("vehicle_speed_estimates.csv", records)
    if not enable_queue:
        return records, None
    clean, pairs = queues.detect_duplicate_tracks(queues.load_positions())
    queue, _ = queues.estimate_queues(clean, queues.load_speeds(), pairs)
    queues.save_queue_results(queue)
    return records, queue


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    request = VideoRequest.model_validate_json((JOB / "request.json").read_text())
    source = next(s for s in registry(ROOT) if s.camera_id == request.camera_id and s.status == "available")
    path = video_path(ROOT, source.filename)
    if checksum(ROOT / WEIGHTS) != WEIGHT_HASH:
        raise ValueError("Unverified detector checkpoint")
    road = source.camera_id == "Road_01"
    if road and checksum(path) != ROAD_HASH:
        raise ValueError("Road_01 differs from the registered motion reference")
    fps, rows, positions, crossings = track(request, source, path)
    write_rows("traffic_features.csv", rows)
    # Member 1's standalone classifier resolves outputs relative to its own script.
    (JOB / "src").mkdir()
    script = shutil.copyfile(ROOT / "src/classify_congestion.py", JOB / "src/classify_congestion.py")
    classified = runpy.run_path(str(script))
    data = classified["data"]
    labels = Counter(data["Congestion_Level"])
    records, queue = motion(positions, road, road and request.roi is None)
    values = [r["speed_pixels_per_second"] for r in records]
    observation = CameraObservation(camera_id=source.camera_id, video_filename=source.filename,
        provenance="processed", start_seconds=request.start_frame / fps,
        end_seconds=(request.start_frame + request.frame_count) / fps, frames=len(rows),
        mean_vehicles=data.Total_Vehicles.mean(), peak_vehicles=data.Total_Vehicles.max(),
        crossings=crossings, total_crossings=sum(crossings.values()),
        occupancy_estimate_pct=data.Vehicle_Occupancy_Percent.mean(), speed_samples=len(values),
        mean_speed_px_s=mean(values) if values else None, median_speed_px_s=median(values) if values else None,
        motion_compensated=road, queue_observations=None if queue is None else len(queue),
        max_queue_vehicles=None if queue is None else max((q["queue_vehicle_count"] for q in queue), default=0),
        max_queue_pixels=None if queue is None else max((q["queue_length_pixels"] for q in queue), default=0),
        congestion_frames={k:labels[k] for k in ("Low","Medium","High")},
        heuristic_congestion=(labels.most_common(1)[0][0] if list(labels.values()).count(max(labels.values())) == 1 else "Tie"))
    report = dict(request=request.model_dump(), observation=observation.model_dump(), fps=fps,
                  checkpoint_sha256=WEIGHT_HASH, detector="YOLO11n", tracker="ByteTrack",
                  low_threshold=classified["low_threshold"], high_threshold=classified["high_threshold"])
    (JOB / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
