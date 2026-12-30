import asyncio
import csv
import hashlib
import io
import time

import httpx
import pytest
from fastapi import FastAPI

from backend.app.config import ROOT
from backend.app.vision import WEIGHTS, VideoRequest, video_path
from backend.app.vision_api import VisionService, router


def exercise(test):
    async def run():
        app = FastAPI()
        app.include_router(router)
        app.state.vision = VisionService(ROOT)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://local/api/vision/") as client:
                await test(client, app.state.vision)
        finally:
            app.state.vision.worker.shutdown()
    asyncio.run(run())


def test_recorded_sources_and_ranges():
    async def check(client, service):
        sources = (await client.get("sources")).json()
        assert len(sources) == 8
        assert sum(s["status"] == "available" for s in sources) == 7
        assert sources[0]["frames"] == 2652 and sources[0]["decodable_frames"] == 2647
        assert any(s["status"] == "invalid" and not s["camera_id"] for s in sources)
        response = await client.get("sources/Road_01/video", headers={"Range":"bytes=0-99"})
        assert response.status_code == 206 and len(response.content) == 100
        assert response.content[4:8] == b"ftyp"
        assert (await client.get("sources/Road_99/video")).status_code == 404
        assert (await client.get("sources/Road_02/observations")).json() == []
        summary = (await client.get("sources/Road_01/observations")).json()
        assert [r["total_crossings"] for r in summary] == [56,57]
        assert sum(r["frames"] for r in summary) == 2647
        assert summary[0]["mean_speed_px_s"] == 53.599 and summary[0]["queue_observations"] == 9
        assert summary[1]["heuristic_congestion"] == "Medium"
        assert all(sum(r["crossings"].values()) == r["total_crossings"] for r in summary)
        with pytest.raises(ValueError):
            video_path(ROOT, "../other.mp4")
    exercise(check)


def test_invalid_jobs_rejected():
    async def check(client, service):
        body = dict(camera_id="Road_01", start_frame=0, frame_count=60)
        for change in [dict(camera_id="../video"), dict(frame_count=0), dict(start_frame=2646),
                       dict(path="outside"), dict(roi=dict(left=40,right=35,top=0,bottom=100)),
                       dict(roi=dict(left=0,right=100,top=0,bottom=101)),
                       dict(roi=dict(left=0,right=100,top=0,bottom=2))]:
            assert (await client.post("jobs", json=body | change)).status_code == 422
        assert (await client.post("jobs", json=body | dict(camera_id="Road_99"))).status_code == 404
        assert (await client.get("jobs/not-a-job/files/report")).status_code == 404
        assert (await client.get("jobs/" + "a"*32 + "/files/worker.log")).status_code == 422
    exercise(check)


def test_failed_worker_is_reported(tmp_path, monkeypatch):
    service = VisionService(ROOT)
    service.directory = tmp_path
    def fail(*args, **kwargs):
        raise OSError("Failed to launch worker")
    monkeypatch.setattr("backend.app.vision_api.subprocess.Popen", fail)
    job = service.submit(VideoRequest(camera_id="Road_01", start_frame=100, frame_count=2))
    service.worker.shutdown()
    result = service.get(job.id)
    assert result.state == "failed" and result.error and not result.observation
    assert service.active is None


@pytest.mark.skipif(not (ROOT / WEIGHTS).is_file() or not (ROOT / "backend/.vision/ultralytics").exists(),
                    reason="Requires restored vision dependencies and YOLO11n")
def test_real_worker_isolation_and_reports():
    def originals():
        return {file:hashlib.sha256(file.read_bytes()).hexdigest()
                for directory in ("outputs","data/videos","src")
                for file in (ROOT / directory).iterdir() if file.is_file()}

    async def check(client, service):
        before = originals()
        ids = []
        for body in [dict(camera_id="Road_01", start_frame=1170, frame_count=150),
                     dict(camera_id="Road_03", start_frame=12, frame_count=45,
                          roi=dict(left=5,top=10,right=95,bottom=95))]:
            start = time.monotonic()
            response = await client.post("jobs", json=body)
            assert response.status_code == 202
            key = response.json()["id"]
            assert key not in ids
            ids.append(key)
            url = "jobs/" + key
            assert (await client.post("jobs", json=body)).status_code == 409
            assert (await client.get(url + "/files/report")).status_code == 409
            progress = []
            while time.monotonic() - start < 300:
                job = (await client.get(url)).json()
                progress.append(job["processed"])
                if job["state"] in ("failed","completed"):
                    break
                await asyncio.sleep(.3)
            assert job["state"] == "completed", job
            assert progress == sorted(progress) and progress[-1] == body["frame_count"]
            report = (await client.get(url + "/files/report")).json()
            o = report["observation"]
            print("Verified", key, round(time.monotonic()-start,2), o)
            assert o == job["observation"] and o["camera_id"] == body["camera_id"]
            assert o["frames"] == sum(o["congestion_frames"].values()) == body["frame_count"]
            assert report["request"]["roi"] == body.get("roi")
            if body["camera_id"] == "Road_01":
                assert o["speed_samples"] > 0 and o["total_crossings"] > 0
                assert o["queue_observations"] is not None
            else:
                assert o["queue_observations"] is None and not o["motion_compensated"]
            table = (await client.get(url + "/files/features")).text
            rows = list(csv.DictReader(io.StringIO(table)))
            assert len(rows) == body["frame_count"] and int(rows[0]["Frame"]) == body["start_frame"]
            assert all(0 <= float(r["Vehicle_Occupancy_Percent"]) <= 100 for r in rows)
            video = await client.get(url + "/files/annotated", headers={"Range":"bytes=0-999"})
            assert video.status_code == 206 and b"ftyp" in video.content
        assert (await client.get("jobs/" + ids[0])).json()["request"]["camera_id"] == "Road_01"
        assert [j["id"] for j in (await client.get("jobs")).json()][:2] == ids[::-1]
        assert originals() == before
    exercise(check)
