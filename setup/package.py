"""Build the two setup downloads: dist/Roundtable-<version>-macOS-setup.zip and -Windows-setup.zip."""
from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "Roundtable"
VERSION = re.search(r'__version__ = "(.+)"', (ROOT / "multivoice/__init__.py").read_text())[1]
SHARED = ["multivoice", "run.py", "voice_preview.py", "config.yaml", "README.md", "LICENSE"]
SETUP = ["setup/common.py", "setup/setup_app.py"]
FILES = {
    "macOS": SHARED + SETUP + ["setup/requirements-macos.txt"],
    "Windows": SHARED + SETUP + ["setup/requirements-windows.txt", "setup/install-windows.ps1"],
}


def tracked(path: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", path], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def add(z: zipfile.ZipFile, source: Path, name: str) -> None:
    data = source.read_bytes()
    if source.suffix in (".bat", ".ps1"):
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    runs = data.startswith(b"#!") or source.suffix == ".command"
    info = zipfile.ZipInfo(f"{APP}/{name}", (2026, 1, 1, 0, 0, 0))
    info.create_system = 3  # Unix, so that macOS keeps the "can be run" permission
    info.external_attr = (0o100755 if runs else 0o100644) << 16
    z.writestr(info, data, zipfile.ZIP_DEFLATED)


def main() -> None:
    (ROOT / "dist").mkdir(exist_ok=True)
    for system, wanted in FILES.items():
        target = ROOT / "dist" / f"{APP}-{VERSION}-{system}-setup.zip"
        with zipfile.ZipFile(target, "w") as z:
            for item in wanted:
                files = tracked(item)
                if not files:
                    raise SystemExit(f"missing: {item}")
                for f in files:
                    add(z, ROOT / f, f)
            for launcher in sorted((ROOT / "setup").glob(f"*({system})*")):
                add(z, launcher, launcher.name)
        print(target.name, f"{target.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
