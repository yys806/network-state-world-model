"""Restore the repository's archived AirV2X source without a network download."""

import hashlib
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "code/artifacts"
ARCHIVE = ARTIFACTS / "reports/legacy-agent-runs/pijwm-sota-survey/airv2x_code.tgz"
ARCHIVE_SHA256 = "e4f233abd0697e766943bedc78a1772012c9ab7920283dd6c8af9cc5205c48c8"
SOURCE = ARTIFACTS / "audit/airv2x-reference" / ARCHIVE_SHA256[:12]


def restore_source() -> Path:
    sha256 = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if sha256 != ARCHIVE_SHA256:
        raise ValueError(f"Historical AirV2X archive checksum differs: {ARCHIVE}")
    if SOURCE.exists():
        if not (SOURCE / "opencood/models/airv2x_v2xvit.py").is_file():
            raise ValueError(f"Incomplete AirV2X source at {SOURCE}")
        return SOURCE
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix="restore-", dir=SOURCE.parent))
    try:
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or "\\" in member.name or ":" in member.name:
                    raise ValueError(f"Unexpected AirV2X archive path: {member.name}")
                if not member.isfile() or path.suffix not in {".py", ".pyx", ".c", ".cpp", ".cu", ".h", ".hpp", ".yaml", ".yml", ".txt", ".json", ".md"}:
                    continue
                target = staging.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        staging.rename(SOURCE)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return SOURCE


if __name__ == "__main__":
    print(restore_source())
