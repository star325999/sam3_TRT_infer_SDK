import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def main():
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation"], cwd=ROOT, check=True)
    wheels = sorted(DIST.glob("*win_amd64.whl"), key=lambda path: path.stat().st_mtime)
    if not wheels:
        raise RuntimeError("platform wheel was not generated")
    wheel = wheels[-1]
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        required = {f"sam3_sdk/models/{name}" for name in (
            "vision-encoder.engine", "text-encoder.engine", "decoder.engine",
            "engine_metadata.json", "bpe_simple_vocab_16e6.txt.gz")}
        missing = required - names
        if missing:
            raise RuntimeError(f"wheel is missing resources: {sorted(missing)}")
    print(f"verified {wheel} ({wheel.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
