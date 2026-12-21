#!/usr/bin/env python3
"""Report misplaced files without following compatibility links or modifying files."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rk_sim.result_paths import results_root  # noqa: E402

SOURCE_SUFFIXES = {
    ".py",
    ".sh",
    ".bash",
    ".js",
    ".mjs",
    ".gd",
    ".cpp",
    ".h",
    ".hpp",
    ".cu",
    ".ipynb",
    ".ts",
    ".rs",
    ".c",
}
OUTPUT_SUFFIXES = {
    ".pt",
    ".pth",
    ".onnx",
    ".safetensors",
    ".log",
    ".jsonl",
    ".ckpt",
    ".appimage",
    ".pack",
    ".pkl",
    ".npy",
}
SKIP = {".git", "__pycache__", ".pytest_cache", ".venv", ".godot", "CMakeFiles"}


def misplaced(source, results):
    for base, forbidden in ((source, OUTPUT_SUFFIXES), (results, SOURCE_SUFFIXES)):
        for folder, dirs, files in os.walk(base, followlinks=False):
            if Path(folder) == source:
                dirs[:] = [d for d in dirs if d not in {".local", "third_party", "build"}]
            dirs[:] = [d for d in dirs if d not in SKIP]
            for name in files:
                path = Path(folder) / name
                if path.is_symlink():
                    continue
                if path.parent == source / "models/p3" and name in {"observer.pt", "gate.pt", "policy.pt"}:
                    continue
                if path.suffix.lower() in forbidden:
                    yield path
                elif base == source and path.suffix == ".npz" and path.is_relative_to(source / "tools"):
                    yield path


def main():
    root = results_root()
    if not root.is_dir():
        print(f"결과 폴더가 없습니다. {root}", file=sys.stderr)
        return 2
    problems = sorted(misplaced(ROOT, root))
    for path in problems:
        print(path)
    print(f"위치 확인이 필요한 파일 {len(problems)}개")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
