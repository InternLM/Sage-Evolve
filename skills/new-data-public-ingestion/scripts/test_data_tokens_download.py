#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from huggingface_hub import hf_hub_download
from manifest_utils import file_entry, make_manifest, write_manifest


OUT = Path("token_download_trials")
OUT.mkdir(exist_ok=True)


def redact(text: str) -> str:
    for key in ["HF_TOKEN", "GITHUB_TOKEN", "ZENODO_TOKEN", "FIGSHARE_TOKEN", "OPENML_API_KEY", "KAGGLE_API_TOKEN"]:
        value = os.environ.get(key)
        if value:
            text = text.replace(value, f"<redacted:{key}>")
    text = re.sub(r"([?&](?:access_token|api_key|X-Amz-Signature|X-Amz-Credential)=)[^&\\s)]+", r"\1<redacted>", text)
    return text


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes(path: Path, data: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def head_text(text: str, n: int = 240) -> str:
    return redact(text).replace("\n", " ")[:n]


def trusted_host(url: str, domain: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == domain or host.endswith(f".{domain}")


def test_huggingface() -> dict[str, Any]:
    token = os.environ["HF_TOKEN"]
    r = requests.get(
        "https://huggingface.co/api/whoami-v2",
        headers={"Authorization": f"Bearer {token}"},
        timeout=20,
    )
    result: dict[str, Any] = {"service": "huggingface", "auth_status": r.status_code, "auth_ok": r.ok}
    if r.ok:
        result["name"] = r.json().get("name")
    else:
        result["error_head"] = head_text(r.text)
        return result
    try:
        path = hf_hub_download(
            repo_id="openai/gsm8k",
            repo_type="dataset",
            filename="README.md",
            token=token,
            local_dir=str(OUT / "huggingface" / "openai__gsm8k"),
        )
        result["download_ok"] = True
        result["file"] = {
            "path": path,
            "size_bytes": Path(path).stat().st_size,
            "sha256": sha256_file(Path(path)),
        }
    except Exception as exc:
        result["download_ok"] = False
        result["error"] = redact(f"{type(exc).__name__}: {exc}")
    return result


def test_github() -> dict[str, Any]:
    token = os.environ["GITHUB_TOKEN"]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    user = requests.get("https://api.github.com/user", headers=headers, timeout=20)
    result: dict[str, Any] = {"service": "github", "auth_status": user.status_code, "auth_ok": user.ok}
    if user.ok:
        result["login"] = user.json().get("login")

    url = "https://api.github.com/repos/openai/openai-cookbook/contents/README.md"
    r = requests.get(url, headers=headers, timeout=20)
    result["metadata_status"] = r.status_code
    result["metadata_ok"] = r.ok
    if not r.ok:
        result["error_head"] = head_text(r.text)
        return result
    download_url = r.json()["download_url"]
    raw = requests.get(download_url, timeout=20)
    result["download_status"] = raw.status_code
    result["download_ok"] = raw.ok
    if raw.ok:
        result["file"] = write_bytes(OUT / "github" / "openai_cookbook_README.md", raw.content)
    else:
        result["error_head"] = head_text(raw.text)
    return result


def test_zenodo() -> dict[str, Any]:
    token = os.environ["ZENODO_TOKEN"]
    deposit = requests.get(
        "https://zenodo.org/api/deposit/depositions",
        params={"size": 1, "access_token": token},
        timeout=20,
    )
    result: dict[str, Any] = {"service": "zenodo", "auth_status": deposit.status_code, "auth_ok": deposit.ok}
    if not deposit.ok:
        result["error_head"] = head_text(deposit.text)
        return result

    for query in ["open data", "iris dataset", "machine learning small dataset", "csv dataset"]:
        search = requests.get(
            "https://zenodo.org/api/records",
            params={"q": query, "size": 50, "access_token": token},
            timeout=20,
        )
        result["search_status"] = search.status_code
        result["search_ok"] = search.ok
        result["search_query"] = query
        if not search.ok:
            result["error_head"] = head_text(search.text)
            return result
        hits = search.json().get("hits", {}).get("hits", [])
        for rec in hits:
            for f in rec.get("files", []):
                size = f.get("size") or 0
                link = f.get("links", {}).get("self") or f.get("links", {}).get("download")
                key = f.get("key") or "zenodo_file"
                if link and 0 < size <= 5_000_000:
                    params = {"access_token": token} if trusted_host(link, "zenodo.org") else None
                    dl = requests.get(link, params=params, timeout=45)
                    result["download_status"] = dl.status_code
                    result["download_ok"] = dl.ok
                    result["record_id"] = rec.get("id")
                    result["source_file"] = key
                    if dl.ok:
                        safe = "".join(c if c.isalnum() or c in ".-_" else "_" for c in key)[:120]
                        result["file"] = write_bytes(OUT / "zenodo" / safe, dl.content)
                    else:
                        result["error_head"] = head_text(dl.text)
                    return result
    result["download_ok"] = False
    result["error_head"] = "No <=5MB downloadable file found in configured search hits."
    return result


def test_figshare() -> dict[str, Any]:
    token = os.environ["FIGSHARE_TOKEN"]
    headers = {"Authorization": f"token {token}"}
    account = requests.get("https://api.figshare.com/v2/account", headers=headers, timeout=20)
    result: dict[str, Any] = {"service": "figshare", "auth_status": account.status_code, "auth_ok": account.ok}
    if account.ok:
        result["account_id"] = account.json().get("id")
    else:
        result["error_head"] = head_text(account.text)
        return result

    search = requests.post(
        "https://api.figshare.com/v2/articles/search",
        headers={**headers, "Content-Type": "application/json"},
        json={"search_for": "open data", "page_size": 20, "order": "published_date", "order_direction": "desc"},
        timeout=20,
    )
    result["search_status"] = search.status_code
    result["search_ok"] = search.ok
    if not search.ok:
        result["error_head"] = head_text(search.text)
        return result
    for item in search.json():
        article_id = item.get("id")
        files = requests.get(f"https://api.figshare.com/v2/articles/{article_id}/files", headers=headers, timeout=20)
        if not files.ok:
            continue
        for f in files.json():
            size = f.get("size") or 0
            link = f.get("download_url")
            name = f.get("name") or "figshare_file"
            if link and 0 < size <= 1_000_000:
                dl = requests.get(link, timeout=30)
                result["download_status"] = dl.status_code
                result["download_ok"] = dl.ok
                result["article_id"] = article_id
                result["source_file"] = name
                if dl.ok:
                    safe = "".join(c if c.isalnum() or c in ".-_" else "_" for c in name)[:120]
                    result["file"] = write_bytes(OUT / "figshare" / safe, dl.content)
                else:
                    result["error_head"] = head_text(dl.text)
                return result
    result["download_ok"] = False
    result["error_head"] = "No <=1MB downloadable file found in first 20 search hits."
    return result


def test_openml() -> dict[str, Any]:
    key = os.environ["OPENML_API_KEY"]
    result: dict[str, Any] = {"service": "openml"}
    meta = requests.get("https://www.openml.org/api/v1/json/data/61", params={"api_key": key}, timeout=20)
    result["metadata_status"] = meta.status_code
    result["metadata_ok"] = meta.ok
    if not meta.ok:
        result["error_head"] = head_text(meta.text)
        return result
    data = meta.json().get("data_set_description", {})
    result["dataset_id"] = data.get("id")
    result["name"] = data.get("name")
    url = data.get("url")
    result["url_present"] = bool(url)
    if not url:
        return result
    params = {"api_key": key} if trusted_host(url, "openml.org") else None
    dl = requests.get(url, params=params, timeout=30)
    result["download_status"] = dl.status_code
    result["download_ok"] = dl.ok
    if dl.ok:
        result["file"] = write_bytes(OUT / "openml" / "dataset_61_iris.arff", dl.content)
    else:
        result["error_head"] = head_text(dl.text)
    return result


def test_kaggle() -> dict[str, Any]:
    result: dict[str, Any] = {"service": "kaggle", "token_present": bool(os.environ.get("KAGGLE_API_TOKEN"))}
    try:
        import kagglehub

        path = Path(kagglehub.dataset_download("uciml/iris", path="Iris.csv"))
        result["download_ok"] = True
        target = OUT / "kaggle" / "uciml_iris_Iris.csv"
        result["file"] = write_bytes(target, path.read_bytes())
        result["source_path"] = str(path)
    except Exception as exc:
        result["download_ok"] = False
        result["error"] = redact(f"{type(exc).__name__}: {exc}")
    return result


def main() -> None:
    tests = [test_huggingface, test_github, test_zenodo, test_figshare, test_openml, test_kaggle]
    results = []
    for fn in tests:
        try:
            results.append(fn())
        except Exception as exc:
            results.append(
                {
                    "service": fn.__name__.replace("test_", ""),
                    "ok": False,
                    "error": redact(f"{type(exc).__name__}: {exc}"),
                }
            )
    outputs = []
    for result in results:
        file_info = result.get("file")
        if isinstance(file_info, dict) and file_info.get("path"):
            outputs.append(file_entry(file_info["path"], f"{result.get('service')}_test_download"))
    ok_count = sum(1 for result in results if result.get("auth_ok") or result.get("download_ok") or result.get("metadata_ok"))
    manifest = make_manifest(
        artifact_type="credential_test",
        script="scripts/test_data_tokens_download.py",
        source={"platform": "mixed", "id": "configured_tokens"},
        inputs=[],
        outputs=outputs,
        metrics={"service_count": len(results), "ok_count": ok_count},
        details={"results": results},
    )
    path = OUT / "token_download_test_manifest.json"
    write_manifest(manifest, path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
