#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO

from manifest_utils import file_entry, make_manifest, write_manifest


def safe_member_path(base: Path, name: str) -> Path:
    base = base.resolve()
    target = (base / name).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise ValueError(f"unsafe archive member path: {name}")
    return target


def copy_limited(src: BinaryIO, target: Path, max_bytes: int) -> int:
    written = 0
    try:
        with target.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(f"archive member exceeds byte limit: {target}")
                dst.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return written


def check_limits(*, file_count: int, member_size: int, total_size: int, max_files: int, max_member_bytes: int, max_total_bytes: int) -> None:
    if file_count > max_files:
        raise ValueError(f"archive exceeds file-count limit: {file_count} > {max_files}")
    if member_size > max_member_bytes:
        raise ValueError(f"archive member exceeds byte limit: {member_size} > {max_member_bytes}")
    if total_size + member_size > max_total_bytes:
        raise ValueError(f"archive exceeds total-byte limit: {total_size + member_size} > {max_total_bytes}")


def extract_zip(
    path: Path,
    out_dir: Path,
    patterns: list[str] | None,
    *,
    max_files: int,
    max_member_bytes: int,
    max_total_bytes: int,
) -> list[Path]:
    extracted = []
    targets: set[Path] = set()
    total_size = 0
    with zipfile.ZipFile(path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            if patterns and not any(p in member.filename for p in patterns):
                continue
            target = safe_member_path(out_dir, member.filename)
            if target in targets:
                raise ValueError(f"duplicate archive member path: {member.filename}")
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing path: {target}")
            check_limits(
                file_count=len(extracted) + 1,
                member_size=member.file_size,
                total_size=total_size,
                max_files=max_files,
                max_member_bytes=max_member_bytes,
                max_total_bytes=max_total_bytes,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src:
                actual_size = copy_limited(src, target, max_member_bytes)
            if actual_size != member.file_size:
                target.unlink(missing_ok=True)
                raise ValueError(f"archive member size mismatch: {member.filename}")
            extracted.append(target)
            targets.add(target)
            total_size += actual_size
    return extracted


def extract_tar(
    path: Path,
    out_dir: Path,
    patterns: list[str] | None,
    *,
    max_files: int,
    max_member_bytes: int,
    max_total_bytes: int,
) -> list[Path]:
    extracted = []
    targets: set[Path] = set()
    total_size = 0
    with tarfile.open(path) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if patterns and not any(p in member.name for p in patterns):
                continue
            target = safe_member_path(out_dir, member.name)
            if target in targets:
                raise ValueError(f"duplicate archive member path: {member.name}")
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing path: {target}")
            check_limits(
                file_count=len(extracted) + 1,
                member_size=member.size,
                total_size=total_size,
                max_files=max_files,
                max_member_bytes=max_member_bytes,
                max_total_bytes=max_total_bytes,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src:
                actual_size = copy_limited(src, target, max_member_bytes)
            if actual_size != member.size:
                target.unlink(missing_ok=True)
                raise ValueError(f"archive member size mismatch: {member.name}")
            extracted.append(target)
            targets.add(target)
            total_size += actual_size
    return extracted


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--patterns", nargs="+", default=None, help="Substring filters for archive member names")
    p.add_argument("--max-files", type=int, default=10_000)
    p.add_argument("--max-member-bytes", type=int, default=2 * 1024**3)
    p.add_argument("--max-total-bytes", type=int, default=10 * 1024**3)
    p.add_argument("--manifest", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.input)
    out_dir = Path(args.out_dir)
    for name in ("max_files", "max_member_bytes", "max_total_bytes"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffixes = "".join(src.suffixes).lower()
    if src.suffix.lower() == ".zip":
        extracted = extract_zip(
            src,
            out_dir,
            args.patterns,
            max_files=args.max_files,
            max_member_bytes=args.max_member_bytes,
            max_total_bytes=args.max_total_bytes,
        )
    elif suffixes.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz")):
        extracted = extract_tar(
            src,
            out_dir,
            args.patterns,
            max_files=args.max_files,
            max_member_bytes=args.max_member_bytes,
            max_total_bytes=args.max_total_bytes,
        )
    else:
        raise ValueError(f"unsupported archive type: {src}")

    manifest_path = Path(args.manifest) if args.manifest else out_dir / "extract_manifest.json"
    manifest = make_manifest(
        artifact_type="profile",
        script="scripts/extract_archive.py",
        source={"platform": "local", "id": str(src)},
        inputs=[file_entry(src, "archive")],
        outputs=[file_entry(p, "extracted_file", base_dir=out_dir) for p in extracted],
        metrics={"file_count": len(extracted), "total_size_bytes": sum(p.stat().st_size for p in extracted)},
        policy={
            "patterns": args.patterns,
            "max_files": args.max_files,
            "max_member_bytes": args.max_member_bytes,
            "max_total_bytes": args.max_total_bytes,
        },
        risks=[] if extracted else [{"level": "medium", "type": "empty_extract", "message": "No files matched extraction patterns."}],
    )
    write_manifest(manifest, manifest_path)
    print(json.dumps({"input": str(src), "files": len(extracted), "out_dir": str(out_dir), "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
