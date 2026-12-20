"""Idempotently bind the copied venv to this unpacked bundle, using stdlib only."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
venv = ROOT / "runtime/venv"
base = ROOT / "runtime/python"
marker = ROOT / "runtime/relocated_root.txt"
previous_root = Path(marker.read_text().strip()) if marker.exists() else ROOT
assert (base / "bin/python3.11").is_file()
assert (venv / "lib/python3.11/site-packages").is_dir()
(venv / "pyvenv.cfg").write_text(
    f"home = {base / 'bin'}\ninclude-system-site-packages = false\nversion = {sys.version.split()[0]}\n"
    f"executable = {base / 'bin/python3.11'}\nprompt = fruit_pi05\n"
)
for name in ("python", "python3", "python3.11"):
    path = venv / "bin" / name
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(os.path.relpath(base / "bin/python3.11", path.parent))
for path in (venv / "bin").iterdir():
    if path.is_symlink() or not path.is_file():
        continue
    raw = path.read_bytes()
    first, separator, rest = raw.partition(b"\n")
    if first.startswith(b"#!") and b"python" in first:
        replacement = path.with_name(path.name + ".relocate_tmp")
        replacement.write_bytes(f"#!{venv / 'bin/python'}\n".encode() + rest)
        replacement.chmod(path.stat().st_mode & 0o777)
        replacement.replace(path)
    elif path.name.startswith("activate") or path.name == "Activate.ps1":
        text = raw.decode()
        text = text.replace(str(previous_root / "runtime/venv"), str(venv))
        replacement = path.with_name(path.name + ".relocate_tmp")
        replacement.write_text(text)
        replacement.chmod(path.stat().st_mode & 0o777)
        replacement.replace(path)
site = venv / "lib/python3.11/site-packages"
(site / "openpi_bundle.pth").write_text(
    os.path.relpath(ROOT / "code/openpi/src", site) + "\n"
    + os.path.relpath(ROOT / "code/openpi/packages/openpi-client/src", site) + "\n"
)
marker.write_text(str(ROOT) + "\n")
print(f"Runtime relocated to {ROOT}")
