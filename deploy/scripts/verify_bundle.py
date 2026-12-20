"""Verify packaged files using only the Python 3.10+ standard library."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def mutable(name):
    return name in {
        "runtime/venv/pyvenv.cfg",
        "runtime/relocated_root.txt",
    } or name.startswith("runtime/venv/bin/")


def checked_path(root, name):
    # Weights live beside deploy. Only this explicit sibling is permitted;
    # other parent traversals and symlinks escaping either tree are rejected.
    allowed = root.parent / "checkpoints" if PurePosixPath(name).parts[:2] == ("..", "checkpoints") else root
    path = root / name
    path.resolve().relative_to(allowed.resolve())
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also verify relocation-modified files; use before first run")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "metadata/file_manifest.json").read_text())
    errors = []
    checked = skipped = 0
    for name, record in manifest["files"].items():
        try:
            path = checked_path(root, name)
            if record["type"] == "symlink":
                if not path.is_symlink() or str(path.readlink()) != record["target"]:
                    raise ValueError("symlink target mismatch")
            elif not args.all and mutable(name):
                skipped += 1
                continue
            elif path.is_symlink() or not path.is_file():
                raise ValueError("missing or wrong file type")
            elif path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
                raise ValueError("size or SHA256 mismatch")
            checked += 1
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    print(json.dumps({"checked": checked, "skipped_relocation_files": skipped, "errors": len(errors)}))
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
