#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from manifest_utils import file_entry, make_manifest, write_manifest


BENCHMARK_SEEDS = {
    "gsm8k": {
        "aliases": ["gsm8k", "grade school math", "math word problems"],
        "canonical": ["openai/gsm8k"],
    },
    "mmlu": {
        "aliases": ["mmlu", "massive multitask language understanding", "multiple choice knowledge"],
        "canonical": ["cais/mmlu"],
    },
    "mbpp": {
        "aliases": ["mbpp", "mostly basic python problems", "python programming problems"],
        "canonical": ["Muennighoff/mbpp"],
    },
    "hotpotqa": {
        "aliases": ["hotpotqa", "multi-hop question answering", "supporting facts qa"],
        "canonical": ["hotpotqa/hotpot_qa"],
    },
}

KAGGLE_SEEDS = {
    "iris": ["uciml/iris"],
}

OPENML_SEEDS = {
    "iris": [{"id": "61", "name": "iris"}],
}

DEFAULT_PROTECTED_SPLITS = ["test", "validation", "dev"]
PRIMARY_RECENCY_FIELDS = ("data_updated_at", "published_date", "publication_date", "upload_date", "created_at")
MAINTENANCE_RECENCY_FIELDS = ("updated_at", "modified_date", "last_modified")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def parse_datetime(value) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def recency_component(candidate: dict, as_of: datetime) -> tuple[float, dict | None]:
    selected_field = None
    selected_value = None
    evidence_type = None
    for field in PRIMARY_RECENCY_FIELDS:
        parsed = parse_datetime(candidate.get(field))
        if parsed is not None:
            selected_field, selected_value, evidence_type = field, parsed, "data_or_publication"
            break
    if selected_value is None:
        for field in MAINTENANCE_RECENCY_FIELDS:
            parsed = parse_datetime(candidate.get(field))
            if parsed is not None:
                selected_field, selected_value, evidence_type = field, parsed, "repository_maintenance"
                break
    if selected_value is None:
        return 0.0, None

    age_days = max(0, (as_of - selected_value).days)
    if age_days <= 365:
        score = 1.0
    elif age_days <= 730:
        score = 0.8
    elif age_days <= 1095:
        score = 0.6
    elif age_days <= 1825:
        score = 0.3
    else:
        score = 0.1
    if evidence_type == "repository_maintenance":
        score *= 0.5
    return round(score, 4), {
        "field": selected_field,
        "value": selected_value.isoformat(),
        "evidence_type": evidence_type,
        "age_days": age_days,
        "as_of": as_of.isoformat(),
    }


def redact(text: str) -> str:
    for key in [
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "ZENODO_TOKEN",
        "FIGSHARE_TOKEN",
        "OPENML_API_KEY",
        "KAGGLE_API_TOKEN",
    ]:
        value = os.environ.get(key)
        if value:
            text = text.replace(value, f"<redacted:{key}>")
    return re.sub(r"([?&](?:access_token|api_key|key|token)=)[^&\s)]+", r"\1<redacted>", text)


def get_json(url: str, headers=None, params=None, timeout=20):
    started = time.time()
    r = requests.get(url, headers=headers, params=params, timeout=timeout)
    return {
        "status_code": r.status_code,
        "ok": r.ok,
        "elapsed_sec": round(time.time() - started, 3),
        "json": r.json() if r.ok and r.text else None,
        "text_head": None if r.ok else redact(r.text[:240]),
        "url": redact(r.url),
    }


def expand_queries(target: str) -> dict:
    key = norm(target).replace(" ", "")
    for bench, seed in BENCHMARK_SEEDS.items():
        if bench in key or any(norm(a).replace(" ", "") in key for a in seed["aliases"]):
            queries = list(dict.fromkeys([bench, *seed["aliases"], target]))
            return {"target": target, "matched_seed": bench, "queries": queries, "canonical": seed["canonical"]}
    words = [target]
    if "math" in norm(target):
        words += ["math reasoning dataset", "word problem dataset", "chain of thought math"]
    if "code" in norm(target) or "python" in norm(target):
        words += ["python programming problems dataset", "code generation dataset", "unit tests programming dataset"]
    if "qa" in norm(target) or "question" in norm(target):
        words += ["question answering dataset", "multi-hop qa dataset", "retrieval qa dataset"]
    canonical = []
    if "multi-hop" in norm(target) or "multihop" in norm(target):
        words += ["hotpotqa", "2wikimultihopqa", "musique qa"]
        canonical += ["hotpotqa/hotpot_qa"]
    return {"target": target, "matched_seed": None, "queries": list(dict.fromkeys(words)), "canonical": canonical}


def evaluate_candidate(candidate: dict, query_plan: dict, policy: dict) -> dict:
    text = norm(" ".join(str(candidate.get(k, "")) for k in ["id", "name", "description", "source"]))
    components = {
        "relevance": 0.0,
        "provenance": 0.0,
        "downloadability": 0.0,
        "license": 0.0,
        "contamination_risk": 0.0,
        "popularity": 0.0,
        "recency": 0.0,
    }
    reject_reasons = []
    review_reasons = []
    for repo in query_plan.get("canonical", []):
        if norm(repo) == norm(str(candidate.get("id", ""))):
            components["relevance"] += 5.0
            components["provenance"] += 1.0
    for q in query_plan["queries"]:
        qn = norm(q)
        if qn and qn in text:
            components["relevance"] += 1.0
        for token in qn.split():
            if len(token) > 2 and token in text:
                components["relevance"] += 0.1
    for q in query_plan["queries"]:
        qn = norm(q)
        ident = norm(str(candidate.get("id", "")))
        name = norm(str(candidate.get("name", "")))
        if qn and (ident.endswith("/" + qn) or name == qn or ident == qn):
            components["relevance"] += 2.0
    components["popularity"] = min(float(candidate.get("popularity", 0) or 0) / 1000.0, 1.0)
    as_of = parse_datetime(policy.get("recency_as_of")) or datetime.now(timezone.utc)
    components["recency"], recency_evidence = recency_component(candidate, as_of)
    if recency_evidence is None:
        review_reasons.append("dataset_date_unknown")
    if candidate.get("gated") is False:
        components["downloadability"] += 0.2
    if candidate.get("evidence", {}).get("seeded"):
        components["provenance"] += 1.0
    if candidate.get("url"):
        components["downloadability"] += 0.3
    if candidate.get("source") == "huggingface":
        components["downloadability"] += 0.4
    if candidate.get("source") == "kaggle" and candidate.get("evidence", {}).get("download_supported_by"):
        components["downloadability"] += 0.3

    license_value = candidate.get("license")
    allowlist = set(policy.get("license_allowlist") or [])
    if license_value and (not allowlist or license_value in allowlist):
        components["license"] += 0.5
    elif not license_value:
        review_reasons.append("license_unknown")

    candidate_id = norm(str(candidate.get("id", "")))
    if query_plan.get("matched_seed") and query_plan["matched_seed"] in candidate_id:
        components["contamination_risk"] -= 1.0
        review_reasons.append("benchmark_family_overlap")
    if candidate.get("gated") and not policy.get("allow_gated"):
        reject_reasons.append("gated_dataset_not_allowed")
    if candidate.get("private") and not policy.get("allow_private"):
        reject_reasons.append("private_dataset_not_allowed")

    score = round(sum(components.values()), 4)
    return {
        "score": score,
        "score_components": {k: round(v, 4) for k, v in components.items()},
        "reject_reasons": reject_reasons,
        "review_reasons": review_reasons,
        "recency_evidence": recency_evidence,
    }


def hf_candidates(query_plan: dict) -> list[dict]:
    out = []
    seen = set()
    for repo_id in query_plan.get("canonical", []):
        try:
            meta = get_json(f"https://huggingface.co/api/datasets/{repo_id}")
            js = meta.get("json") or {}
            if meta["ok"]:
                seen.add(repo_id)
                out.append(
                    {
                        "source": "huggingface",
                        "id": repo_id,
                        "url": f"https://huggingface.co/datasets/{repo_id}",
                        "downloads": js.get("downloads"),
                        "likes": js.get("likes"),
                        "gated": js.get("gated"),
                        "private": js.get("private"),
                        "tags": js.get("tags", [])[:30],
                        "last_modified": js.get("lastModified"),
                        "popularity": (js.get("downloads") or 0) + 10 * (js.get("likes") or 0),
                        "evidence": {"api_status": meta["status_code"]},
                    }
                )
        except Exception as exc:
            out.append({"source": "huggingface", "id": repo_id, "error": redact(f"{type(exc).__name__}: {exc}")})
    for q in query_plan["queries"][:8]:
        try:
            payload = get_json("https://huggingface.co/api/datasets", params={"search": q}, timeout=25)
            for item in (payload.get("json") or [])[:10]:
                repo_id = item.get("id")
                if not repo_id or repo_id in seen:
                    continue
                seen.add(repo_id)
                out.append(
                    {
                        "source": "huggingface",
                        "id": repo_id,
                        "url": f"https://huggingface.co/datasets/{repo_id}",
                        "downloads": item.get("downloads"),
                        "likes": item.get("likes"),
                        "gated": item.get("gated"),
                        "tags": item.get("tags", [])[:30],
                        "last_modified": item.get("lastModified"),
                        "popularity": (item.get("downloads") or 0) + 10 * (item.get("likes") or 0),
                        "query": q,
                    }
                )
        except Exception as exc:
            out.append({"source": "huggingface", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def github_candidates(query_plan: dict) -> list[dict]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    out = []
    seen = set()
    for q in query_plan["queries"][:6]:
        try:
            payload = get_json(
                "https://api.github.com/search/repositories",
                headers=headers,
                params={"q": f"{q} dataset benchmark", "per_page": 10, "sort": "stars"},
                timeout=25,
            )
            for item in (payload.get("json") or {}).get("items", [])[:10]:
                repo = item.get("full_name")
                if not repo or repo in seen:
                    continue
                seen.add(repo)
                out.append(
                    {
                        "source": "github",
                        "id": repo,
                        "url": item.get("html_url"),
                        "description": item.get("description"),
                        "stars": item.get("stargazers_count"),
                        "updated_at": item.get("updated_at"),
                        "popularity": item.get("stargazers_count") or 0,
                        "query": q,
                    }
                )
        except Exception as exc:
            out.append({"source": "github", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def zenodo_candidates(query_plan: dict) -> list[dict]:
    out = []
    token = os.environ.get("ZENODO_TOKEN")
    params_base = {"size": 10}
    if token:
        params_base["access_token"] = token
    for q in query_plan["queries"][:4]:
        try:
            params = {**params_base, "q": q}
            payload = get_json("https://zenodo.org/api/records", params=params, timeout=25)
            for rec in (payload.get("json") or {}).get("hits", {}).get("hits", [])[:10]:
                files = rec.get("files", [])
                out.append(
                    {
                        "source": "zenodo",
                        "id": str(rec.get("id")),
                        "url": rec.get("links", {}).get("html"),
                        "name": rec.get("metadata", {}).get("title"),
                        "description": rec.get("metadata", {}).get("description", "")[:500],
                        "doi": rec.get("doi"),
                        "publication_date": rec.get("metadata", {}).get("publication_date"),
                        "updated_at": rec.get("updated"),
                        "files": len(files),
                        "popularity": rec.get("stats", {}).get("downloads") or 0,
                        "query": q,
                    }
                )
        except Exception as exc:
            out.append({"source": "zenodo", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def figshare_candidates(query_plan: dict) -> list[dict]:
    out = []
    token = os.environ.get("FIGSHARE_TOKEN")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"token {token}"
    seen = set()
    for q in query_plan["queries"][:4]:
        try:
            r = requests.post(
                "https://api.figshare.com/v2/articles/search",
                headers=headers,
                json={"search_for": q, "page_size": 10, "order": "published_date", "order_direction": "desc"},
                timeout=25,
            )
            payload = {
                "status_code": r.status_code,
                "ok": r.ok,
                "json": r.json() if r.ok and r.text else None,
                "text_head": None if r.ok else r.text[:240],
            }
            for item in payload.get("json") or []:
                article_id = str(item.get("id"))
                if not article_id or article_id in seen:
                    continue
                seen.add(article_id)
                out.append(
                    {
                        "source": "figshare",
                        "id": article_id,
                        "url": item.get("url_public_html") or item.get("url"),
                        "name": item.get("title"),
                        "description": item.get("description", "")[:500] if item.get("description") else None,
                        "doi": item.get("doi"),
                        "published_date": item.get("published_date"),
                        "modified_date": item.get("modified_date"),
                        "popularity": item.get("views") or 0,
                        "query": q,
                        "evidence": {"api_status": payload["status_code"]},
                    }
                )
        except Exception as exc:
            out.append({"source": "figshare", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def openml_candidates(query_plan: dict) -> list[dict]:
    out = []
    key = os.environ.get("OPENML_API_KEY")
    seen = set()
    target_text = norm(" ".join([query_plan["target"], *query_plan["queries"]]))
    for seed_key, items in OPENML_SEEDS.items():
        if seed_key in target_text:
            for item in items:
                did = item["id"]
                seen.add(did)
                out.append(
                    {
                        "source": "openml",
                        "id": did,
                        "url": f"https://www.openml.org/search?type=data&status=active&id={did}",
                        "name": item["name"],
                        "popularity": 0,
                        "query": seed_key,
                        "evidence": {"seeded": True},
                    }
                )
    for q in query_plan["queries"][:4]:
        try:
            params = {"limit": 25}
            if key:
                params["api_key"] = key
            payload = get_json("https://www.openml.org/api/v1/json/data/list", params=params, timeout=12)
            data = (payload.get("json") or {}).get("data", {}).get("dataset", [])
            if isinstance(data, dict):
                data = [data]
            matched = []
            qn = norm(q)
            for item in data:
                name = norm(str(item.get("name", "")))
                did = str(item.get("did") or item.get("id") or "")
                if qn and (qn in name or name in qn or did == qn):
                    matched.append(item)
            for item in matched[:10]:
                did = str(item.get("did") or item.get("id") or "")
                if not did or did in seen:
                    continue
                seen.add(did)
                out.append(
                    {
                        "source": "openml",
                        "id": did,
                        "url": f"https://www.openml.org/search?type=data&status=active&id={did}",
                        "name": item.get("name"),
                        "version": item.get("version"),
                        "format": item.get("format"),
                        "upload_date": item.get("upload_date"),
                        "popularity": item.get("NumberOfDownloads") or 0,
                        "query": q,
                        "evidence": {"api_status": payload["status_code"]},
                    }
                )
        except Exception as exc:
            out.append({"source": "openml", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def kaggle_candidates(query_plan: dict) -> list[dict]:
    out = []
    seen = set()
    target_text = norm(" ".join([query_plan["target"], *query_plan["queries"]]))
    for key, handles in KAGGLE_SEEDS.items():
        if key in target_text:
            for handle in handles:
                seen.add(handle)
                out.append(
                    {
                        "source": "kaggle",
                        "id": handle,
                        "url": f"https://www.kaggle.com/datasets/{handle}",
                        "name": handle,
                        "popularity": 0,
                        "query": key,
                        "evidence": {"seeded": True, "download_supported_by": "kagglehub"},
                    }
                )
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        for q in query_plan["queries"][:4]:
            try:
                for ds in api.dataset_list(search=q, max_size=1_000_000)[:10]:
                    handle = getattr(ds, "ref", None) or f"{getattr(ds, 'ownerName', '')}/{getattr(ds, 'slug', '')}"
                    if not handle or handle in seen:
                        continue
                    seen.add(handle)
                    out.append(
                        {
                            "source": "kaggle",
                            "id": handle,
                            "url": f"https://www.kaggle.com/datasets/{handle}",
                            "name": getattr(ds, "title", None),
                            "size": getattr(ds, "totalBytes", None),
                            "data_updated_at": getattr(ds, "lastUpdated", None),
                            "popularity": getattr(ds, "voteCount", 0) or 0,
                            "query": q,
                        }
                    )
            except Exception as exc:
                out.append({"source": "kaggle", "query": q, "error": redact(f"{type(exc).__name__}: {exc}")})
    except Exception as exc:
        if out:
            out.append(
                {
                    "source": "kaggle",
                    "query": "__legacy_search__",
                    "warning": "legacy Kaggle API search unavailable; seeded Kaggle candidates may still be downloadable with kagglehub",
                    "error": redact(f"{type(exc).__name__}: {exc}"),
                }
            )
        else:
            out.append({"source": "kaggle", "query": "__legacy_search__", "error": redact(f"{type(exc).__name__}: {exc}")})
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--target-type",
        choices=["benchmark", "capability", "failure_slice", "domain", "language", "mixed"],
        default="mixed",
    )
    p.add_argument("--benchmark-train", choices=["allow", "review", "block"], default="review")
    p.add_argument("--protected-splits", nargs="+", default=DEFAULT_PROTECTED_SPLITS)
    p.add_argument("--license-allowlist", nargs="*", default=[])
    p.add_argument("--max-download-bytes", type=int, default=None)
    p.add_argument("--allow-gated", action="store_true")
    p.add_argument("--allow-private", action="store_true")
    p.add_argument(
        "--recency-as-of",
        default=datetime.now(timezone.utc).date().isoformat(),
        help="ISO date used to compute reproducible dataset-recency scores",
    )
    p.add_argument(
        "--sources",
        nargs="+",
        default=["huggingface", "github", "zenodo", "figshare", "openml", "kaggle"],
        choices=["huggingface", "github", "zenodo", "figshare", "openml", "kaggle"],
        help="Discovery sources to query. Use a subset to avoid slow external services.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    query_plan = expand_queries(args.target)
    policy = {
        "benchmark_train": args.benchmark_train,
        "protected_splits": args.protected_splits,
        "license_allowlist": args.license_allowlist,
        "max_download_bytes": args.max_download_bytes,
        "allow_gated": args.allow_gated,
        "allow_private": args.allow_private,
        "recency_as_of": args.recency_as_of,
    }
    target_spec = {
        "target": args.target,
        "target_type": args.target_type,
        "training_policy": policy,
        "query_plan": query_plan,
    }
    source_fns = {
        "huggingface": hf_candidates,
        "github": github_candidates,
        "zenodo": zenodo_candidates,
        "figshare": figshare_candidates,
        "openml": openml_candidates,
        "kaggle": kaggle_candidates,
    }
    candidates = []
    for source in args.sources:
        candidates.extend(source_fns[source](query_plan))
    for c in candidates:
        c.update(evaluate_candidate(c, query_plan, policy))
    ranked = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)
    (out_dir / "target_spec.json").write_text(json.dumps(target_spec, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "query_plan.json").write_text(json.dumps(query_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "ranked_candidates.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = make_manifest(
        artifact_type="discovery",
        script="scripts/discover_datasets.py",
        source={"platform": "mixed", "id": args.target},
        inputs=[],
        outputs=[
            file_entry(out_dir / "target_spec.json", "target_spec"),
            file_entry(out_dir / "query_plan.json", "query_plan"),
            file_entry(out_dir / "candidates.json", "candidates"),
            file_entry(out_dir / "ranked_candidates.json", "ranked_candidates"),
        ],
        metrics={
            "query_count": len(query_plan["queries"]),
            "candidate_count": len(candidates),
            "source_count": len(args.sources),
            "sources": args.sources,
        },
        policy=policy,
        details={"query_plan": query_plan},
    )
    write_manifest(manifest, out_dir / "discovery_manifest.json")
    print(
        json.dumps(
            {
                "queries": len(query_plan["queries"]),
                "sources": args.sources,
                "candidates": len(candidates),
                "out_dir": str(out_dir),
                "manifest": str(out_dir / "discovery_manifest.json"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
