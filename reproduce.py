"""Run PinLaw with installed dependencies or a private virtual environment."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".pinlaw-env"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CHECK = """import importlib.metadata as m
from pathlib import Path
from zipfile import ZipFile, is_zipfile
import sys
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    name,expected = line.split("==")
    if m.version(name).split("+")[0] != expected:
        sys.exit(1)
"""


def installed(python):
    return (
        Path(python).exists()
        and subprocess.run(
            [str(python), "-B", "-c", CHECK, str(ROOT / "requirements.txt")],
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def interpreter():
    for candidate in (sys.executable, PYTHON):
        if installed(candidate):
            return str(candidate)
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise SystemExit("Use 64-bit Python 3.11, 3.12 or 3.13. Python 3.11 is recommended.")
    print("Installing the pinned dependencies in .pinlaw-env (first run only).", flush=True)
    if not PYTHON.exists():
        subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    pip = [str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check"]
    if sys.platform in ("win32", "linux"):
        use_cuda = shutil.which("nvidia-smi") and "cpu" not in sys.argv[1:]
        build = "cu126" if use_cuda else "cpu"
        index = f"https://download.pytorch.org/whl/{build}"
        subprocess.run([*pip, "--index-url", index, "torch==2.7.0"], check=True)
    subprocess.run([*pip, "-r", str(ROOT / "requirements.txt")], check=True)
    return str(PYTHON)


def unpack_models():
    """Materialize the binary inputs bundled with the GitHub checkout."""
    from report import DATASETS, HORIZONS, SEEDS

    paths = [Path("data", f"{name}.npz") for name in DATASETS]
    for name in DATASETS:
        for horizon in HORIZONS:
            paths.append(Path("stats", name, f"{horizon}.pt"))
            paths.extend(Path("checkpoints", name, str(horizon), f"{seed}.pt") for seed in SEEDS)
    missing = [path for path in paths if not (ROOT / path).is_file()]
    if not missing:
        return
    archive = ROOT / "PinLaw-Reproduce.zip"
    if not is_zipfile(archive):
        raise SystemExit("Download PinLaw-Reproduce.zip with git lfs pull, then run again.")
    print(f"Extracting {len(missing)} input files from {archive.name}...", flush=True)
    with ZipFile(archive) as z:
        for path in missing:
            dest = ROOT / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".partial")
            with z.open("PinLaw/" + path.as_posix()) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            tmp.replace(dest)


def main():
    arguments = sys.argv[1:]
    if arguments == ["--report"]:
        return subprocess.call([sys.executable, "-B", str(ROOT / "report.py")])
    if "--help" in arguments or "-h" in arguments:
        print(__doc__)
        print("  python reproduce.py [--datasets ETTh1 ETTh2] [--horizons 96 720] [--seeds 2021]")
        print("  --device auto|cuda|cpu   --max-batch N   --output DIR")
        print("  --stats DIR   --checkpoints DIR")
        print("  --retrain   Train the selected models and then evaluate the new checkpoints.")
        print("  --report    Aggregate the recorded scores only (no external packages).")
        return 0
    unpack_models()
    executable = interpreter()
    return subprocess.call([executable, "-B", "-u", str(ROOT / "evaluate.py"), *arguments])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
