#!/usr/bin/env python3
"""Prepare the official AA-LCR release for the generic self-eval runner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


DATASET_ID = "AA-LCR"
QUESTIONS_FILENAME = "AA-LCR_Dataset.csv"
ARCHIVE_RELATIVE_PATH = Path("extracted_text/AA-LCR_extracted-text.zip")
REQUIRED_COLUMNS = {
    "document_category",
    "document_set_id",
    "question_id",
    "question",
    "answer",
    "data_source_filenames",
    "input_tokens",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the official AA-LCR CSV and document archive to self-eval JSONL."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory containing AA-LCR_Dataset.csv and extracted_text/AA-LCR_extracted-text.zip",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New JSONL path; existing files are never overwritten",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_text(value: Any, label: str, row_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"CSV row {row_number}: {label} must be non-empty")
    return value


def safe_member_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return path.as_posix()


def document_member(category: str, document_set_id: str, filename: str) -> str:
    for value, label in (
        (category, "document_category"),
        (document_set_id, "document_set_id"),
        (filename, "data source filename"),
    ):
        path = PurePosixPath(value)
        if path.is_absolute() or len(path.parts) != 1 or path.parts[0] in {".", ".."} or "\\" in value:
            raise ValueError(f"unsafe {label}: {value!r}")
    return f"lcr/{category}/{document_set_id}/{filename}"


def build_prompt(documents: list[str], question: str) -> str:
    documents_text = "\n\n".join(
        f"BEGIN DOCUMENT {index}:\n{text}\nEND DOCUMENT {index}"
        for index, text in enumerate(documents, start=1)
    )
    return (
        "BEGIN INPUT DOCUMENTS\n\n"
        f"{documents_text}\n\n"
        "END INPUT DOCUMENTS\n\n"
        "Answer the following question using the input documents provided above.\n\n"
        "START QUESTION\n\n"
        f"{question}\n\n"
        "END QUESTION"
    )


def load_questions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - headers)
        if missing:
            raise ValueError(f"questions CSV is missing columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("questions CSV contains no rows")
    return rows


def prepare(dataset_dir: Path, output: Path) -> dict[str, Any]:
    dataset_dir = dataset_dir.expanduser().resolve()
    output = output.expanduser().resolve()
    questions_path = dataset_dir / QUESTIONS_FILENAME
    archive_path = dataset_dir / ARCHIVE_RELATIVE_PATH

    if not dataset_dir.is_dir():
        raise ValueError(f"dataset directory does not exist: {dataset_dir}")
    if not questions_path.is_file():
        raise ValueError(f"questions CSV does not exist: {questions_path}")
    if not archive_path.is_file():
        raise ValueError(f"document archive does not exist: {archive_path}")
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"output parent directory does not exist: {output.parent}")

    questions = load_questions(questions_path)
    seen_ids: set[str] = set()
    total_documents = 0
    temporary_path: Path | None = None

    try:
        # The official archive stores UTF-8 filenames but omits the ZIP UTF-8
        # flag on at least one member, so CP437's default decoding mojibakes it.
        with zipfile.ZipFile(archive_path, metadata_encoding="utf-8") as archive:
            members: set[str] = set()
            normalized_members: dict[str, str] = {}
            for info in archive.infolist():
                member = safe_member_name(info.filename)
                if member in members:
                    raise ValueError(f"document archive contains duplicate member: {member}")
                members.add(member)
                normalized_member = unicodedata.normalize("NFC", member)
                if normalized_member in normalized_members:
                    raise ValueError(
                        "document archive contains Unicode-equivalent duplicate members: "
                        f"{normalized_members[normalized_member]!r} and {member!r}"
                    )
                normalized_members[normalized_member] = member
                if not info.is_dir() and info.flag_bits & 0x1:
                    raise ValueError(f"document archive contains encrypted member: {member}")

            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
            )
            os.close(fd)
            temporary_path = Path(temporary_name)
            with temporary_path.open("w", encoding="utf-8", newline="\n") as target:
                for row_number, row in enumerate(questions, start=2):
                    question_id = require_text(row.get("question_id"), "question_id", row_number).strip()
                    item_id = f"aa-lcr-{question_id}"
                    if item_id in seen_ids:
                        raise ValueError(f"CSV row {row_number}: duplicate question_id {question_id!r}")
                    seen_ids.add(item_id)

                    category = require_text(
                        row.get("document_category"), "document_category", row_number
                    ).strip()
                    document_set_id = require_text(
                        row.get("document_set_id"), "document_set_id", row_number
                    ).strip()
                    question = require_text(row.get("question"), "question", row_number)
                    answer = require_text(row.get("answer"), "answer", row_number)
                    filename_field = require_text(
                        row.get("data_source_filenames"), "data_source_filenames", row_number
                    )
                    filenames = [name.strip() for name in filename_field.split(";")]
                    if any(not name for name in filenames):
                        raise ValueError(f"CSV row {row_number}: data_source_filenames contains an empty name")

                    documents: list[str] = []
                    for filename in filenames:
                        requested_member = document_member(category, document_set_id, filename)
                        member = normalized_members.get(unicodedata.normalize("NFC", requested_member))
                        if member is None:
                            raise ValueError(
                                f"CSV row {row_number}: document is absent from ZIP: {requested_member}"
                            )
                        try:
                            documents.append(archive.read(member).decode("utf-8"))
                        except UnicodeDecodeError as exc:
                            raise ValueError(
                                f"CSV row {row_number}: document is not UTF-8: {member}"
                            ) from exc

                    input_tokens_text = require_text(
                        row.get("input_tokens"), "input_tokens", row_number
                    ).strip()
                    try:
                        input_tokens = int(input_tokens_text)
                    except ValueError as exc:
                        raise ValueError(
                            f"CSV row {row_number}: input_tokens must be an integer"
                        ) from exc

                    output_row = {
                        "id": item_id,
                        "prompt": build_prompt(documents, question),
                        "judge_prompt": question,
                        "reference": answer,
                        "metadata": {
                            "dataset_id": DATASET_ID,
                            "question_id": question_id,
                            "document_category": category,
                            "document_set_id": document_set_id,
                            "data_source_filenames": filenames,
                            "reported_input_tokens": input_tokens,
                        },
                    }
                    target.write(json.dumps(output_row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    total_documents += len(documents)

        temporary_path.replace(output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "status": "succeeded",
        "dataset_id": DATASET_ID,
        "dataset_dir": str(dataset_dir),
        "questions_path": str(questions_path),
        "questions_sha256": sha256_file(questions_path),
        "archive_path": str(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "output": str(output),
        "output_sha256": sha256_file(output),
        "items": len(questions),
        "referenced_documents": total_documents,
    }


def main() -> int:
    args = parse_args()
    try:
        summary = prepare(Path(args.dataset_dir), Path(args.output))
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
