import csv
import hashlib
import io
import json
from pathlib import Path

from .config import API_VERSION, MANIFEST, MANIFEST_SHA256, METADATA, TRAIN, VALIDATION
from .schemas import ArtifactIssue, Sensor, SensorCatalog, SystemInfo


def file_issue(key: str, exc: OSError) -> ArtifactIssue:
    reason = "missing" if isinstance(exc, FileNotFoundError) else "unreadable"
    return ArtifactIssue(path=key, reason=reason)


def parse_catalog(raw: bytes) -> SensorCatalog:
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if rows.fieldnames != list(Sensor.model_fields):
        raise ValueError("Unexpected sensor columns")
    sensors = [Sensor.model_validate(row) for row in rows]
    if any(sensor.index != index for index, sensor in enumerate(sensors)):
        raise ValueError("Sensor indices must be contiguous and ordered")
    if len({s.sensor_id for s in sensors}) != len(sensors):
        raise ValueError("Duplicate sensor ID")
    return SensorCatalog(sensors=sensors)


def inspect_artifacts(root: Path) -> tuple[SystemInfo, SensorCatalog | None]:
    info = SystemInfo(
        api_version=API_VERSION, sensor_count=0, freeze_commit=None, verified_files=0, issues=[],
        video_features_present=(root / "outputs/final_traffic_feature_table.csv").is_file(),
        simulated_network_present=(root / "configs/camera_network_simulated.json").is_file(),
    )
    catalog = None
    try:
        raw = (root / MANIFEST).read_bytes()
        if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
            info.issues.append(ArtifactIssue(path=MANIFEST, reason="checksum_mismatch"))
            return info, None
        manifest = json.loads(raw)
        info.freeze_commit = manifest["baseline_commit"]
    except OSError as exc:
        info.issues.append(file_issue(MANIFEST, exc))
        return info, None

    # Only the trusted manifest supplies paths. No dataset loading or model imports.
    for key, item in manifest["artifacts"].items():
        if item["kind"] not in {"model", "preprocessing", "source"} and key not in (TRAIN, VALIDATION):
            continue
        try:
            with (root / key).open("rb") as stream:
                if key == METADATA:
                    raw = stream.read()
                    digest = hashlib.sha256(raw).hexdigest()
                else:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item["sha256"]:
                info.issues.append(ArtifactIssue(path=key, reason="checksum_mismatch"))
                continue
            if key == METADATA:
                catalog = parse_catalog(raw)
                info.sensor_count = catalog.count
            info.verified_files += 1
        except OSError as exc:
            info.issues.append(file_issue(key, exc))
        except (ValueError, csv.Error):
            info.issues.append(ArtifactIssue(path=key, reason="invalid_metadata"))
    return info, catalog
