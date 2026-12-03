#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from manifest_utils import file_entry, make_manifest, write_manifest


DEFAULT_MAX_DOWNLOAD_BYTES = 10 * 1024**3


def redact(text: str) -> str:
    for key in ["HF_TOKEN", "GITHUB_TOKEN", "ZENODO_TOKEN", "FIGSHARE_TOKEN", "OPENML_API_KEY", "KAGGLE_API_TOKEN"]:
        value = os.environ.get(key)
        if value:
            text = text.replace(value, f"<redacted:{key}>")
    return re.sub(r"([?&](?:access_token|api_key|key|token|X-Amz-Signature|X-Amz-Credential)=)[^&\s)]+", r"\1<redacted>", text)


def request(method: str, url: str, *, retries: int = 3, timeout: int = 30, **kwargs) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.request(method, url, timeout=timeout, **kwargs)
            if r.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
                r.close()
                time.sleep(2 * (attempt + 1))
                continue
            return r
        except Exception as exc:
            last = exc
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(redact(f"{type(last).__name__}: {last}"))


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ".-_" else "_" for c in name)[:160] or "file"


def trusted_host(url: str, *domains: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


class DownloadBudget:
    def __init__(self, limit: int) -> None:
        if limit <= 0:
            raise ValueError("--max-download-bytes must be positive")
        self.limit = limit
        self.used = 0

    def reserve_known_size(self, size: int) -> None:
        if self.used + size > self.limit:
            raise ValueError(f"download exceeds total-byte limit: {self.used + size} > {self.limit}")

    def copy_response(self, response: requests.Response, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            response.close()
            raise FileExistsError(f"refusing to overwrite existing path: {path}")
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
        os.close(fd)
        temp_path = Path(temp_name)
        written = 0
        try:
            content_length = response.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                self.reserve_known_size(int(content_length))
            with temp_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    if self.used + written + len(chunk) > self.limit:
                        raise ValueError(
                            f"download exceeds total-byte limit: "
                            f"{self.used + written + len(chunk)} > {self.limit}"
                        )
                    output.write(chunk)
                    written += len(chunk)
            os.link(temp_path, path)
            temp_path.unlink()
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        finally:
            response.close()
        self.used += written
        return path

    def account_local_files(self, paths: list[Path]) -> None:
        size = sum(path.stat().st_size for path in paths)
        self.reserve_known_size(size)
        self.used += size


def download_url(
    url: str,
    out_dir: Path,
    budget: DownloadBudget,
    filename: str | None = None,
    headers=None,
    params=None,
) -> Path:
    r = request("GET", url, headers=headers, params=params, timeout=60, stream=True)
    if not r.ok:
        try:
            message = r.text[:240]
        finally:
            r.close()
        raise RuntimeError(redact(f"GET {url} failed: {r.status_code} {message}"))
    if not filename:
        filename = Path(urlparse(r.url).path).name or "downloaded_file"
    return budget.copy_response(r, out_dir / safe_name(filename))


def github_download(args) -> tuple[dict, list[Path], dict]:
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if args.url:
        direct_headers = dict(headers)
        if token and trusted_host(args.url, "github.com", "githubusercontent.com"):
            direct_headers["Authorization"] = f"Bearer {token}"
        path = download_url(
            args.url,
            Path(args.local_dir),
            args._budget,
            filename=args.filename,
            headers=direct_headers,
        )
        source = {"platform": "github", "id": args.id or redact(args.url), "url": redact(args.url)}
        return source, [path], {"mode": "url"}
    if not args.repo or not args.path:
        raise ValueError("github requires --url or --repo plus --path")
    api_url = f"https://api.github.com/repos/{args.repo}/contents/{args.path}"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if args.revision:
        api_url += f"?ref={args.revision}"
    r = request("GET", api_url, headers=headers, timeout=30)
    if not r.ok:
        raise RuntimeError(redact(f"GitHub contents failed: {r.status_code} {r.text[:240]}"))
    data = r.json()
    if isinstance(data, list):
        raise ValueError("github --path resolved to a directory; provide a file path")
    dl = data.get("download_url")
    if not dl:
        raise ValueError("github response has no download_url")
    path = download_url(dl, Path(args.local_dir), args._budget, filename=args.filename or Path(args.path).name)
    source = {"platform": "github", "id": args.repo, "url": f"https://github.com/{args.repo}", "revision": args.revision}
    return source, [path], {"mode": "repo_path", "repo": args.repo, "path": args.path, "sha": data.get("sha")}


def openml_download(args) -> tuple[dict, list[Path], dict]:
    key = os.environ.get("OPENML_API_KEY")
    if not args.id:
        raise ValueError("openml requires --id dataset_id")
    params = {"api_key": key} if key else {}
    meta = request("GET", f"https://www.openml.org/api/v1/json/data/{args.id}", params=params, timeout=30)
    if not meta.ok:
        raise RuntimeError(redact(f"OpenML metadata failed: {meta.status_code} {meta.text[:240]}"))
    data = meta.json().get("data_set_description", {})
    url = data.get("url")
    if not url:
        raise ValueError("OpenML metadata has no download url")
    name = args.filename or f"openml_{args.id}_{safe_name(data.get('name') or 'dataset')}.arff"
    download_params = params if trusted_host(url, "openml.org") else None
    path = download_url(url, Path(args.local_dir), args._budget, filename=name, params=download_params)
    source = {
        "platform": "openml",
        "id": str(args.id),
        "url": f"https://www.openml.org/search?type=data&status=active&id={args.id}",
        "revision": data.get("version"),
        "license": data.get("licence") or data.get("license"),
    }
    return source, [path], {"metadata": data}


def kaggle_download(args) -> tuple[dict, list[Path], dict]:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Kaggle downloads require kagglehub; install requirements-data-pipeline.txt"
        ) from exc
    if not args.id:
        raise ValueError("kaggle requires --id dataset_handle, e.g. uciml/iris")
    out_dir = Path(args.local_dir)
    downloaded = Path(kagglehub.dataset_download(args.id, path=args.path))
    if downloaded.is_file():
        target = out_dir / safe_name(args.filename or downloaded.name)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing path: {target}")
        args._budget.account_local_files([downloaded])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, target)
        files = [target]
    else:
        source_files = [p for p in downloaded.rglob("*") if p.is_file()]
        target_dir = out_dir / safe_name(args.id.replace("/", "__"))
        if target_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing path: {target_dir}")
        args._budget.account_local_files(source_files)
        shutil.copytree(downloaded, target_dir)
        files = [p for p in target_dir.rglob("*") if p.is_file()]
    source = {"platform": "kaggle", "id": args.id, "url": f"https://www.kaggle.com/datasets/{args.id}"}
    return source, files, {"source_path": str(downloaded), "path": args.path}


def zenodo_download(args) -> tuple[dict, list[Path], dict]:
    token = os.environ.get("ZENODO_TOKEN")
    if not args.id:
        raise ValueError("zenodo requires --id record_id")
    params = {"access_token": token} if token else {}
    r = request("GET", f"https://zenodo.org/api/records/{args.id}", params=params, timeout=30)
    if not r.ok:
        raise RuntimeError(redact(f"Zenodo record failed: {r.status_code} {r.text[:240]}"))
    rec = r.json()
    files = []
    for item in rec.get("files", []):
        key = item.get("key") or item.get("filename") or "zenodo_file"
        if args.path and args.path not in key:
            continue
        link = item.get("links", {}).get("self") or item.get("links", {}).get("download")
        if not link:
            continue
        download_params = params if trusted_host(link, "zenodo.org") else None
        files.append(download_url(link, Path(args.local_dir), args._budget, filename=key, params=download_params))
        if args.path:
            break
    if not files:
        raise ValueError("no Zenodo files matched")
    source = {
        "platform": "zenodo",
        "id": str(args.id),
        "url": rec.get("links", {}).get("html"),
        "revision": rec.get("doi"),
        "license": (rec.get("metadata", {}).get("license") or {}).get("id")
        if isinstance(rec.get("metadata", {}).get("license"), dict)
        else rec.get("metadata", {}).get("license"),
    }
    return source, files, {"record": {"id": rec.get("id"), "doi": rec.get("doi"), "title": rec.get("metadata", {}).get("title")}}


def figshare_download(args) -> tuple[dict, list[Path], dict]:
    token = os.environ.get("FIGSHARE_TOKEN")
    headers = {"Authorization": f"token {token}"} if token else {}
    if not args.id:
        raise ValueError("figshare requires --id article_id")
    article = request("GET", f"https://api.figshare.com/v2/articles/{args.id}", headers=headers, timeout=30)
    if not article.ok:
        raise RuntimeError(redact(f"Figshare article failed: {article.status_code} {article.text[:240]}"))
    article_json = article.json()
    r = request("GET", f"https://api.figshare.com/v2/articles/{args.id}/files", headers=headers, timeout=30)
    if not r.ok:
        raise RuntimeError(redact(f"Figshare files failed: {r.status_code} {r.text[:240]}"))
    files = []
    for item in r.json():
        name = item.get("name") or "figshare_file"
        if args.path and args.path not in name:
            continue
        link = item.get("download_url")
        if not link:
            continue
        files.append(download_url(link, Path(args.local_dir), args._budget, filename=name))
        if args.path:
            break
    if not files:
        raise ValueError("no Figshare files matched")
    license_info = article_json.get("license")
    source = {
        "platform": "figshare",
        "id": str(args.id),
        "url": article_json.get("url_public_html") or article_json.get("url"),
        "revision": article_json.get("version"),
        "license": license_info.get("name") if isinstance(license_info, dict) else license_info,
    }
    return source, files, {"article": {"id": article_json.get("id"), "title": article_json.get("title"), "doi": article_json.get("doi")}}


DOWNLOADERS = {
    "github": github_download,
    "openml": openml_download,
    "kaggle": kaggle_download,
    "zenodo": zenodo_download,
    "figshare": figshare_download,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, choices=sorted(DOWNLOADERS))
    p.add_argument("--id", help="Platform id: dataset id, record id, article id, or dataset handle")
    p.add_argument("--repo", help="GitHub repo owner/name")
    p.add_argument("--path", help="Platform path/filter, e.g. GitHub file path or Kaggle file path")
    p.add_argument("--url", help="Direct URL for GitHub/raw downloads")
    p.add_argument("--revision", help="Commit/ref/version when applicable")
    p.add_argument("--filename", help="Override output filename")
    p.add_argument("--local-dir", required=True)
    p.add_argument(
        "--max-download-bytes",
        type=int,
        default=DEFAULT_MAX_DOWNLOAD_BYTES,
        help="Maximum total bytes copied into the destination (default: 10 GiB)",
    )
    p.add_argument("--manifest", default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.local_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        args._budget = DownloadBudget(args.max_download_bytes)
        source, paths, details = DOWNLOADERS[args.source](args)
        outputs = [file_entry(path, "downloaded_file", base_dir=out_dir) for path in paths]
        manifest = make_manifest(
            artifact_type="download",
            script="scripts/download_public_dataset.py",
            source=source,
            inputs=[],
            outputs=outputs,
            metrics={"file_count": len(outputs), "total_size_bytes": sum(o.get("size_bytes", 0) for o in outputs)},
            details={
                **details,
                "request": {
                    k: redact(v) if isinstance(v, str) else v
                    for k, v in vars(args).items()
                    if k != "manifest" and not k.startswith("_")
                },
            },
        )
        manifest_path = Path(args.manifest) if args.manifest else out_dir / "download_manifest.json"
        write_manifest(manifest, manifest_path)
        print(json.dumps({"ok": True, "source": args.source, "files": len(outputs), "manifest": str(manifest_path)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "source": args.source, "error": redact(f"{type(exc).__name__}: {exc}")}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
