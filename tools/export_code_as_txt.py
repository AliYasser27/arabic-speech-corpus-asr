#!/usr/bin/env python3
"""Copy every project .py file to .txt for submission portals.

The original .py files are never modified. Directory structure is preserved so
same-named files (for example the two ``video_downloader.py`` modules) do not
collide.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

EXCLUDED_DIRS = {
    ".git", ".github", "__pycache__", "venv", "venv312", "python_runtime",
    "data", "results", "assets", "submission",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1],
        help="Repository root (default: parent of tools/)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("submission/code_txt"),
        help="Output directory for .txt copies",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    count = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        target = out / rel.with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1

    print(f"Wrote {count} .txt file(s) to {out}")


if __name__ == "__main__":
    main()
