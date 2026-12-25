"""Checks everything prepare_model.py needs and prints a report.

Run it from the backend folder with the virtual environment active:
    python check_setup.py
Then copy the whole output and send it to whoever is helping you.
"""
import importlib
import importlib.metadata as md
import os
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

problems = []


def show(status, label, detail=""):
    mark = {True: "OK ", False: "!! ", None: "-- "}[status]
    print(f"[{mark}] {label}" + (f": {detail}" if detail else ""))
    if status is False:
        problems.append(label)


print("=" * 60)
print("1. Python and virtual environment")
v = sys.version_info
show((3, 10) <= (v.major, v.minor) < (3, 15), "Python version", f"{platform.python_version()} (need 3.10 to 3.14, 3.11 recommended)")
show(sys.prefix != sys.base_prefix, "Virtual environment active", sys.prefix if sys.prefix != sys.base_prefix else "NO - run venv\\Scripts\\Activate.ps1 first")
show(Path("main.py").exists() and Path("prepare_model.py").exists(), "Running from the backend folder", os.getcwd())

print("\n2. Packages")
packages = [
    ("fastapi", "fastapi"), ("pydantic_settings", "pydantic-settings"), ("sqlalchemy", "sqlalchemy"),
    ("bcrypt", "bcrypt"), ("jwt", "PyJWT"), ("soundfile", "soundfile"), ("librosa", "librosa"),
    ("psutil", "psutil"), ("torch", "torch"), ("torchaudio", "torchaudio"), ("TTS", "coqui-tts"),
    ("faster_whisper", "faster-whisper"), ("speechbrain", "speechbrain"), ("audioseal", "audioseal"),
]
torch_mod = None
for module, dist in packages:
    try:
        m = importlib.import_module(module)
        try:
            ver = md.version(dist)
        except Exception:
            ver = "?"
        show(True, dist, ver)
        if module == "torch":
            torch_mod = m
    except Exception as e:
        show(False, dist, f"cannot import ({type(e).__name__}: {str(e)[:120]})")
        if "dll" in str(e).lower() or "winerror" in str(e).lower():
            print("      Hint: install the Microsoft Visual C++ Redistributable (x64) from microsoft.com, then restart.")

print("\n3. GPU")
if torch_mod:
    cuda = torch_mod.cuda.is_available()
    show(None, "PyTorch build", f"{torch_mod.__version__}, CUDA {torch_mod.version.cuda}")
    show(None, "CUDA GPU visible to PyTorch", f"{cuda}" + (f" ({torch_mod.cuda.get_device_name(0)})" if cuda else " (fine for CPU use)"))
else:
    show(None, "GPU", "skipped because torch is not installed")

print("\n4. FFmpeg")
for tool in ("ffmpeg", "ffprobe"):
    path = shutil.which(tool)
    show(bool(path), tool, path or "not found on PATH (restart VS Code after installing)")

print("\n5. Memory and disk space")
try:
    import psutil
    vm = psutil.virtual_memory()
    show(vm.available / 1024**3 >= 3, "Free memory now", f"{vm.available / 1024**3:.1f} GB of {vm.total / 1024**3:.1f} GB (the model needs about 3 GB or more)")
except Exception:
    show(None, "Free memory", "psutil missing")
free_gb = shutil.disk_usage(Path.home()).free / 1024**3
show(free_gb >= 6, "Free disk space", f"{free_gb:.1f} GB (need about 6 GB for the model and cache)")

print("\n6. Settings from .env")
show(Path(".env").exists(), ".env file exists")
try:
    from config import settings
    show(settings.xtts_license_accepted, "XTTS_LICENSE_ACCEPTED", str(settings.xtts_license_accepted) + ("" if settings.xtts_license_accepted else " - must be true"))
    show(None, "DEVICE", settings.device)
    show(None, "DEBUG / DEV_SKIP_CONSENT", f"{settings.debug} / {settings.dev_skip_consent}")
    show(None, "MIN_FREE_RAM_GB", str(settings.min_free_ram_gb))
    if settings.device == "cuda" and torch_mod and not torch_mod.cuda.is_available():
        show(False, "DEVICE=cuda but no GPU is visible", "set DEVICE=cpu in .env or fix the CUDA install")
except Exception as e:
    show(False, "Reading settings", f"{type(e).__name__}: {str(e)[:150]}")

print("\n7. Internet access to the model host")
for label, url in [
    ("huggingface.co (home page)", "https://huggingface.co"),
    ("XTTS-v2 config.json (small test file)", "https://huggingface.co/coqui/XTTS-v2/resolve/main/config.json"),
]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            body = r.read(2000)
            show(True, label, f"HTTP {r.status}, received {len(body)} bytes")
    except Exception as e:
        show(False, label, f"{type(e).__name__}: {str(e)[:120]}")

print("\n8. Downloaded model files")
model_dir = None
try:
    from TTS.utils.generic_utils import get_user_data_dir
    model_dir = Path(get_user_data_dir("tts")) / "tts_models--multilingual--multi-dataset--xtts_v2"
except Exception:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    model_dir = Path(base) / "tts" / "tts_models--multilingual--multi-dataset--xtts_v2"
print(f"      Folder: {model_dir}")
expected = {"model.pth": 1.8, "config.json": 0.0, "vocab.json": 0.0, "dvae.pth": 0.15, "speakers_xtts.pth": 0.005, "mel_stats.pth": 0.0}
if model_dir.exists():
    for name, min_gb in expected.items():
        f = model_dir / name
        if f.exists():
            gb = f.stat().st_size / 1024**3
            show(gb >= min_gb, name, f"{gb:.2f} GB" + ("" if gb >= min_gb else " - too small, download incomplete"))
        else:
            show(False, name, "missing")
else:
    show(None, "Model folder", "not created yet (nothing downloaded so far)")

print("\n" + "=" * 60)
if problems:
    print(f"{len(problems)} problem(s) found:")
    for p in problems:
        print(f"  - {p}")
else:
    print("Everything checks out. Run:  python prepare_model.py")
