#!/usr/bin/env python3
"""Download and prepare the official AcademicEval base test settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


REPOSITORY = "ulab-ai/AcademicEval"
DEFAULT_REVISION = "7d69a2f4fd8abd15bb858917a9d7a7e9e4f92da4"
SETTINGS = {
    "title_10K": ("title", "test_title_short_"),
    "abs_9K": ("abstract", "test_abstract_short_"),
    "intro_8K": ("introduction", "test_introduction_short_"),
    "related_34K": ("related_work", "test_related_short_"),
}


INSTRUCTIONS = {
    "title": (
        "Please craft a title highly summarizing the main theme from the above provided "
        "Target Content. The title should be of appropriate length (strictly limited to "
        "about 10 words). The title should also include and highlight the core and most "
        "critical theme of the Target Content, ignoring minor and redundant information. "
        "Please ensure that the title captures the essence of the Target Content in a "
        "clear and concise manner. Please output the title directly without including "
        "other redundant or irrelevant text."
    ),
    "abstract": (
        "Please craft an abstract summarizing the key points from the above provided "
        "Target Content. The abstract should be of appropriate length (around 200 words) "
        "and include the main theme, significant findings or arguments, and conclusions "
        "of the Target Content. Please ensure that the abstract captures the essence of "
        "the Target Content in a clear, coherent, and succinct manner. Please output the "
        "abstract directly without including other redundant or irrelevant text."
    ),
    "introduction": (
        "Please craft an introduction summarizing the key points from the above provided "
        "Target Content. The introduction should be of appropriate length (about 1000 to "
        "1500 words). The introduction should first describe the topic or main theme of "
        "the Target Content, then provide relevant background knowledge, and summarize "
        "the existing relevant research on this topic from the Target Content, point out "
        "their advantages and disadvantages, and highly summarize the specific research "
        "problem and problem statement targeted by the Target Content. Next, describe in "
        "detail the core approach or insights proposed by the Target Content on this "
        "topic, and include any necessary experimental results. Then, use about 3 short "
        "paragraphs (each paragraph is about 50 words) to highly summarize the approach "
        "or insights proposed in the Target Content, as well as the experimental results. "
        "Finally, briefly give an overview of the Target Content's structure. Please "
        "ensure that the introduction captures the essence of the Target Content in a "
        "clear, coherent, and succinct manner. Please output the introduction directly "
        "without including other redundant or irrelevant text."
    ),
    "related_work": (
        "Given the Target Content and its Abstract and Title, along with its Target "
        "Citations (including Target Citation Title and Abstract), please craft a related "
        "work summarizing the key points from the above provided Target Citations. There "
        "is no specific length requirement or limit for the entire related work (it is "
        "best to keep it around 500 to 1000 words), but each Target Citation that appears "
        "in the related work needs to be highly summarized in extremely concise and short "
        "sentences. You can refer to the topic or main theme described by the Target "
        "Content and its Abstract and Title to filter irrelevant information in the "
        "Target Citations and leverage relevant information. Furthermore, you can "
        "categorize the relevant Target Citations, briefly summarize the advantages and "
        "disadvantages of each categorization, and explain the advantages of the approach "
        "proposed in the Target Content. Please ensure that the related work captures all "
        "the relevant key points of the Target Citations in a clear, coherent, and "
        "succinct manner. Please output the related work directly without including other "
        "redundant or irrelevant text."
    ),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_text(row: dict[str, Any], field: str, source: Path) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: {field} must be non-empty text")
    return value


def source_filename(setting: str, listed_name: str) -> str:
    if not listed_name.endswith(".json") or "/" in listed_name or "\\" in listed_name:
        raise ValueError(f"{setting}: unsafe test filename {listed_name!r}")
    return SETTINGS[setting][1] + listed_name


def download_source(source_dir: Path, revision: str, workers: int) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}"
    downloads: list[tuple[str, Path]] = []

    def fetch_bytes(url: str) -> bytes:
        for attempt in range(1, 9):
            try:
                return urllib.request.urlopen(url, timeout=180).read()
            except urllib.error.HTTPError as exc:
                if exc.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == 8:
                    raise
                retry_after = exc.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 30)
                time.sleep(delay)
            except (TimeoutError, urllib.error.URLError):
                if attempt == 8:
                    raise
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"failed to download {url}")

    for setting in SETTINGS:
        setting_dir = source_dir / setting
        setting_dir.mkdir(parents=True, exist_ok=True)
        list_url = f"{base}/{setting}/test.txt?download=true"
        list_path = setting_dir / "test.txt"
        if list_path.is_file() and list_path.stat().st_size:
            list_data = list_path.read_bytes()
        else:
            list_data = fetch_bytes(list_url)
            list_path.write_bytes(list_data)
        names = list_data.decode("utf-8").splitlines()
        names = [name.strip() for name in names if name.strip()]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{setting}: empty or duplicate entries in official test.txt")
        for name in names:
            filename = source_filename(setting, name)
            url = f"{base}/{setting}/{urllib.parse.quote(filename)}?download=true"
            downloads.append((url, setting_dir / filename))

    def fetch(item: tuple[str, Path]) -> None:
        url, destination = item
        if destination.is_file() and destination.stat().st_size:
            return
        data = fetch_bytes(url)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(fetch, downloads))


def load_test_paths(source_dir: Path, setting: str) -> list[Path]:
    list_path = source_dir / setting / "test.txt"
    if not list_path.is_file():
        raise ValueError(f"missing official split list: {list_path}")
    names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"{list_path}: test list must be non-empty and unique")
    paths = [source_dir / setting / source_filename(setting, name) for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"missing {len(missing)} source files; first missing: {missing[0]}")
    return paths


def render_standard(sample: dict[str, Any], task: str, source: Path) -> tuple[str, str]:
    title = require_text(sample, "title", source)
    abstract = require_text(sample, "abstract", source)
    content = require_text(sample, "main_content", source)
    reference = require_text(sample, "gt", source)
    if task == "title":
        content = content.replace(title, "")
        prompt = (
            "Please read the following Target Content carefully and summarize the Target "
            "Content as required.\n"
            f"### Target Content: {content}\n"
            f"### Target Content Abstract: {abstract}\n"
        )
    elif task == "abstract":
        prompt = (
            "Please read the following Target Content carefully and summarize the Target "
            "Content as required.\n"
            f"### Target Content: {content}\n"
            f"### Target Content Title: {title}\n"
        )
    else:
        prompt = (
            "Please read the following Target Content carefully and summarize the Target "
            "Content as required.\n"
            f"### Target Content: {content}\n"
            f"### Target Content Title: {title}\n"
            f"### Target Content Abstract: {abstract}\n"
        )
    return prompt + INSTRUCTIONS[task], reference


def render_related(sample: Any, source: Path) -> tuple[str, str, dict[str, Any]]:
    if not isinstance(sample, list) or len(sample) < 2 or not all(isinstance(x, dict) for x in sample):
        raise ValueError(f"{source}: related-work sample must be an array of target plus citations")
    target = sample[0]
    reference = require_text(target, "gt", source)
    prompt = (
        "Please read the following Target Content and Target Citations carefully and "
        "summarize the Target Citations according to the topic of the Target Content as "
        "required.\n"
    )
    for index, citation in enumerate(sample[1:]):
        prompt += (
            f"### Target Citation {index}:\n"
            f" Target Citation Title: {require_text(citation, 'title', source)}\n"
            f" Target Citation Abstract: {require_text(citation, 'abstract', source)}\n"
        )
    prompt += (
        f"### Target Content: {require_text(target, 'main_content', source)}\n"
        f"### Target Content Title: {require_text(target, 'title', source)}\n"
        f"### Target Content Abstract: {require_text(target, 'abstract', source)}\n"
        + INSTRUCTIONS["related_work"]
    )
    return prompt, reference, target


def prepare(source_dir: Path, output: Path, revision: str) -> dict[str, Any]:
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")
    manifest_path = output.with_suffix(".manifest.json")
    if manifest_path.exists():
        raise SystemExit(f"refusing to overwrite existing manifest: {manifest_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    source_records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output.name + ".", suffix=".part", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for setting, (task, unused_prefix) in SETTINGS.items():
                counts[setting] = 0
                for source in load_test_paths(source_dir, setting):
                    data = source.read_bytes()
                    sample = json.loads(data)
                    if task == "related_work":
                        prompt, reference, metadata_source = render_related(sample, source)
                    else:
                        if not isinstance(sample, dict):
                            raise ValueError(f"{source}: sample must be an object")
                        prompt, reference = render_standard(sample, task, source)
                        metadata_source = sample
                    url = require_text(metadata_source, "url", source)
                    paper_id = url.rstrip("/").split("/")[-1]
                    item_id = f"{setting}:{paper_id}"
                    if item_id in seen:
                        raise ValueError(f"{source}: duplicate item ID {item_id}")
                    seen.add(item_id)
                    digest = sha256_bytes(data)
                    row = {
                        "id": item_id,
                        "prompt": prompt,
                        "reference": reference,
                        "task": task,
                        "setting": setting,
                        "url": url,
                        "source_file_sha256": digest,
                    }
                    for field in ("published", "updated", "primary_cat", "paper_cat", "authors", "cats"):
                        if field in metadata_source:
                            row[field] = metadata_source[field]
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    source_records.append({
                        "path": str(source.resolve()), "sha256": digest, "item_id": item_id,
                    })
                    counts[setting] += 1
        Path(temporary_name).replace(output)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    output_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1.0",
        "dataset": "AcademicEval",
        "repository": REPOSITORY,
        "revision": revision,
        "license": "CC-BY-4.0",
        "settings": counts,
        "rows": sum(counts.values()),
        "output": str(output.resolve()),
        "output_sha256": output_sha256,
        "source_files": source_records,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {key: manifest[key] for key in ("output", "rows", "settings", "output_sha256")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-workers", type=int, default=4)
    args = parser.parse_args()
    if args.download_workers < 1:
        raise SystemExit("--download-workers must be positive")
    if args.download:
        download_source(args.source_dir, args.revision, args.download_workers)
    if not args.source_dir.is_dir():
        raise SystemExit(f"source directory does not exist: {args.source_dir}")
    print(json.dumps(prepare(args.source_dir, args.output, args.revision), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
