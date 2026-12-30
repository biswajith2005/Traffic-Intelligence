import asyncio
import csv
import shutil

import httpx
import pytest

from backend.app.config import MANIFEST, METADATA, ROOT
from backend.app.main import create_app
from backend.app.readiness import parse_catalog


def responses(root=ROOT):
    async def request():
        app = create_app(root)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://local") as client:
                return [await client.get(path) for path in (
                    "/api/health", "/api/system", "/api/sensors", "/openapi.json")]

    return asyncio.run(request())


def test_merged_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    health, system, catalog, spec = responses()
    assert all(r.status_code == 200 for r in (health, system, catalog, spec))
    assert health.json() == {"status": "ok", "sensors_ready": True, "artifacts_ready": True}
    info = system.json()
    assert info["mode"] == "historical_replay"
    assert info["forecasting_ready"]
    assert info["placement_ready"] and info["verified_files"] == 72 and not info["issues"]
    assert info["sensor_count"] == 207
    assert {path: set(route) for path, route in spec.json()["paths"].items()} == {
        "/api/health": {"get"}, "/api/system": {"get"}, "/api/sensors": {"get"},
        "/api/replay/metadata": {"get"}, "/api/replay/frame": {"post"},
        "/api/forecast": {"post"}, "/api/forecast/export/{file_type}": {"post"},
        "/api/placement/candidates": {"get"}, "/api/placement/optimize": {"post"},
        "/api/robustness/jobs": {"post"}, "/api/robustness/jobs/{job_id}": {"get"},
        "/api/robustness/jobs/{job_id}/export/{format}": {"get"},
        "/api/vision/sources": {"get"}, "/api/vision/sources/{camera_id}/video": {"get"},
        "/api/vision/sources/{camera_id}/observations": {"get"}, "/api/vision/jobs": {"get", "post"},
        "/api/vision/jobs/{job_id}": {"get"}, "/api/vision/jobs/{job_id}/files/{kind}": {"get"},
    }
    with (ROOT / METADATA).open(encoding="utf-8-sig", newline="") as stream:
        expected = [dict(index=int(r["index"]), sensor_id=r["sensor_id"],
                         latitude=float(r["latitude"]), longitude=float(r["longitude"]))
                    for r in csv.DictReader(stream)]
    assert len({s["sensor_id"] for s in expected}) == len(expected) == 207
    assert catalog.json() == {"dataset": "METR-LA", "count": 207, "sensors": expected}


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_or_untrusted_manifest(tmp_path, corrupt):
    if corrupt:
        manifest = tmp_path / MANIFEST
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(b"{}")
    health, system, catalog, _ = responses(tmp_path)
    assert health.json()["status"] == "degraded"
    assert system.json()["issues"] == [
        {"path": MANIFEST, "reason": "checksum_mismatch" if corrupt else "missing"}]
    assert catalog.status_code == 503
    assert str(tmp_path) not in system.text


def test_missing_models_and_tampered_metadata(tmp_path):
    for relative in (MANIFEST, METADATA):
        (tmp_path / relative).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / relative, tmp_path / relative)
    health, system, catalog, _ = responses(tmp_path)
    assert health.json() == {"status": "degraded", "sensors_ready": True, "artifacts_ready": False}
    assert catalog.status_code == 200
    assert system.json()["verified_files"] == 1
    assert not system.json()["video_features_present"]
    with (tmp_path / METADATA).open("ab") as stream:
        stream.write(b" ")
    health, system, catalog, _ = responses(tmp_path)
    assert not health.json()["sensors_ready"]
    assert catalog.status_code == 503
    assert {"path": METADATA, "reason": "checksum_mismatch"} in system.json()["issues"]


@pytest.mark.parametrize("field,value", [(0, "2"), (1, "773869"), (2, "NaN"), (3, "-181")])
def test_malformed_catalog(field, value):
    rows = (ROOT / METADATA).read_text(encoding="utf-8-sig").splitlines()
    cells = rows[2].split(",")
    cells[field] = value
    rows[2] = ",".join(cells)
    with pytest.raises(ValueError):
        parse_catalog("\n".join(rows).encode())
