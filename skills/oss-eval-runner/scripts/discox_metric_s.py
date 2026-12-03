#!/usr/bin/env python3
"""Judge existing DiscoX rollouts with the official multi-stage Metric-S workflow."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import self_eval as se  # noqa: E402


UPSTREAM_COMMIT = "fab17983fceb169f561b5bcce422e1a62cc24196"
PROMPTS_URL = (
    "https://raw.githubusercontent.com/ByteDance-Seed/DiscoX/"
    f"{UPSTREAM_COMMIT}/eval/prompts.py"
)
PROMPTS_SHA256 = "306b22738ba2ef097ad5d53260f110e38d381c520d050dcf7c4d715f788f4a52"
PROMPT_NAMES = {
    "instruct_sp", "instruct_up", "checkpoints_sp", "checkpoints_up",
    "accuracy_sp", "up", "fluency_sp", "appropiate_sp",
    "self_critique_sp", "self_critique_up", "checkpoints_final_sp",
    "checkpoints_final_up", "accuracy_final_sp", "accuracy_final_up",
    "fluency_final_sp", "fluency_final_up", "appropiate_final_sp",
    "appropiate_final_up",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Shared self-eval config JSON")
    parser.add_argument("--dataset-config", required=True, help="DiscoX dataset config JSON")
    parser.add_argument("--rollouts", required=True, help="Existing rollouts.jsonl")
    parser.add_argument("--output-dir", required=True, help="New output directory")
    parser.add_argument("--secrets-config", help="Named API-key JSON")
    parser.add_argument("--official-prompts", help="Local official eval/prompts.py override")
    parser.add_argument("--limit", type=int, help="Judge only the first N selected rows")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent items")
    parser.add_argument("--progress-file", help="progress.log path; defaults to <output-dir>/progress.log")
    parser.add_argument("--progress-total", type=int, help="Denominator for the k/total counter; defaults to selected item count")
    parser.add_argument("--run-label", help="Run tag shown on each progress line")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_official_prompts(path: str | None) -> tuple[dict[str, str], str]:
    if path:
        source_path = Path(path).expanduser().resolve()
        source = source_path.read_bytes()
        origin = str(source_path)
    else:
        with urllib.request.urlopen(PROMPTS_URL, timeout=60) as response:
            source = response.read()
        origin = PROMPTS_URL
    digest = sha256_bytes(source)
    if digest != PROMPTS_SHA256:
        raise ValueError(
            f"official prompt checksum mismatch: expected {PROMPTS_SHA256}, got {digest}"
        )
    tree = ast.parse(source.decode("utf-8"), filename=origin)
    prompts: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in PROMPT_NAMES:
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                prompts[target.id] = value
    missing = sorted(PROMPT_NAMES - set(prompts))
    if missing:
        raise ValueError("official prompt source is missing: " + ", ".join(missing))
    return prompts, origin


def read_jsonl(path: Path, id_field: str) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = str(row.get(id_field, ""))
            if not item_id or item_id in seen:
                raise ValueError(f"{path}:{number}: missing or duplicate {id_field}")
            seen.add(item_id)
            rows.append(row)
    return rows


def extract_json(value: str) -> Any:
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", value)
    return json.loads(match.group(1).strip() if match else value)


class OfficialJudge:
    def __init__(self, settings: dict[str, Any], secret: str, secrets: list[str]):
        self.settings = settings
        self.secret = secret
        self.secrets = secrets
        self.request_count = 0
        self.lock = threading.Lock()

    def call(self, system: str, user: str, *, parse_json: bool) -> tuple[Any, dict[str, Any]]:
        # This payload matches upstream runs/run.py judging mode: temperature=0,
        # top_p=0.7, and no explicit output-token limit.
        payload = {
            "model": self.settings["model"],
            "top_p": 0.7,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        with self.lock:
            self.request_count += 1
        def request_and_parse() -> dict[str, Any]:
            response = se.http_json(
                se.chat_url(self.settings["api_base"]), method="POST",
                payload=payload, secret=self.secret,
                timeout=self.settings["timeout_seconds"],
            )
            content = se.extract_content(response)
            value = extract_json(content) if parse_json else content
            return {"response": response, "value": value}

        result, attempts, error = se.retry_call(
            request_and_parse,
            self.settings["retries"], self.secrets,
        )
        if result is None:
            raise RuntimeError(error or "judge request failed")
        evidence = {
            "request": se.redact_data(payload, self.secrets),
            "raw_response": se.redact_data(result["response"], self.secrets),
            "attempts": attempts,
        }
        return result["value"], evidence


def format_judge_value(value: Any) -> str:
    # str(...) is intentional: this is how upstream passes intermediate Python
    # objects into the de-duplication and final-attribution prompt templates.
    return str(value)


def score_results(acc: list[Any], ckpt: list[Any], flu: list[Any], app: list[Any]) -> tuple[int, int, int]:
    accuracy_mapping = {
        "整体无问题": 0, "普通": -5, "Major": -5, "严重": -10,
        "Critical": -10, "非常严重": -50, "Extremely Critical": -50,
    }
    correctness_mapping = {"错误": -5, "正确": 0}
    fluency_mapping = {"无问题": 0, "有问题": -2, "整体无问题": 0}
    appropriate_mapping = {"无问题": 0, "有问题": -5, "整体无问题": 0}
    accuracy = 60
    for item in acc:
        accuracy += accuracy_mapping.get(item.get("问题严重程度"), -5)
    for item in ckpt:
        accuracy += correctness_mapping.get(item.get("判断结果"), 0)
    fluency = 20 + sum(fluency_mapping.get(item.get("问题严重程度"), 0) for item in flu)
    appropriate = 20 + sum(appropriate_mapping.get(item.get("问题严重程度"), 0) for item in app)
    return max(accuracy, 0), max(fluency, 0), max(appropriate, 0)


def judge_one(
    source: dict[str, Any], rollout: dict[str, Any], prompts: dict[str, str], judge: OfficialJudge
) -> dict[str, Any]:
    item_id = str(source["id"])
    candidate = rollout.get("candidate")
    if rollout.get("status") != "succeeded" or not isinstance(candidate, str) or not candidate.strip():
        return {"item_id": item_id, "status": "failed", "error": "source rollout failed"}
    evidence: dict[str, Any] = {}
    try:
        instruction, evidence["instruction_following"] = judge.call(
            prompts["instruct_sp"],
            prompts["instruct_up"].format(prompt=source["ori_text"], response=candidate),
            parse_json=False,
        )
        match = re.search(r"是否存在问题：\s*([^\s])", instruction)
        if match and match.group(1) == "是":
            return {
                "item_id": item_id, "status": "succeeded", "score": 0,
                "domain_score": [0, 0, 0], "instruction_following": instruction,
                "details": evidence, "metadata": rollout.get("metadata", {}),
            }

        initial: dict[str, Any] = {}
        calls = (
            ("accuracy", "accuracy_sp", "up", {"ori_text": source["ori_text"], "response": candidate}),
            ("checkpoints", "checkpoints_sp", "checkpoints_up", {
                "ori_text": source["ori_text"], "response": candidate,
                "checkpoints": source["reference_list"],
            }),
            ("fluency", "fluency_sp", "up", {"ori_text": source["ori_text"], "response": candidate}),
            ("appropiate", "appropiate_sp", "up", {"ori_text": source["ori_text"], "response": candidate}),
        )
        for name, system_name, user_name, values in calls:
            initial[name], evidence[f"initial_{name}"] = judge.call(
                prompts[system_name], prompts[user_name].format(**values), parse_json=True
            )

        adjustment, evidence["self_critique"] = judge.call(
            prompts["self_critique_sp"],
            prompts["self_critique_up"].format(
                checkpoints_judge_result=format_judge_value(initial["checkpoints"]),
                accuracy_judge_result=format_judge_value(initial["accuracy"]),
                fluency_judge_result=format_judge_value(initial["fluency"]),
                style_judge_result=format_judge_value(initial["appropiate"]),
            ),
            parse_json=False,
        )
        final: dict[str, Any] = {}
        final_calls = (
            ("accuracy", "accuracy_final_sp", "accuracy_final_up", "accuracy_judge_result"),
            ("appropiate", "appropiate_final_sp", "appropiate_final_up", "style_judge_result"),
            ("checkpoints", "checkpoints_final_sp", "checkpoints_final_up", "checkpoints_judge_result"),
            ("fluency", "fluency_final_sp", "fluency_final_up", "fluency_judge_result"),
        )
        for name, system_name, user_name, result_name in final_calls:
            final[name], evidence[f"final_{name}"] = judge.call(
                prompts[system_name],
                prompts[user_name].format(**{
                    result_name: format_judge_value(initial[name]), "adjustment": adjustment,
                }),
                parse_json=True,
            )
        dimensions = score_results(
            final["accuracy"], final["checkpoints"], final["fluency"], final["appropiate"]
        )
        return {
            "item_id": item_id, "status": "succeeded", "score": sum(dimensions),
            "domain_score": list(dimensions), "instruction_following": instruction,
            "initial_judgment": initial, "self_critique": adjustment,
            "final_judgment": final, "details": evidence,
            "metadata": rollout.get("metadata", {}),
        }
    except Exception as exc:
        return {
            "item_id": item_id, "status": "failed",
            "error": f"{type(exc).__name__}: {exc}", "details": evidence,
            "metadata": rollout.get("metadata", {}),
        }


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_workers < 1:
        raise ValueError("--max-workers must be positive")
    config_path = Path(args.config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    rollout_path = Path(args.rollouts).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    base = se.load_config(config_path)
    config, dataset_id, input_path, enabled = se.load_dataset_config(dataset_config_path, base)
    if dataset_id != "DiscoX" or not enabled or dataset_id not in config["enabled_datasets"]:
        raise ValueError("official Metric-S runner requires enabled dataset_id='DiscoX'")
    prompts, prompt_origin = load_official_prompts(args.official_prompts)
    sources = read_jsonl(input_path, config["fields"]["id"])
    if args.limit is not None:
        sources = sources[: args.limit]
    rollouts = read_jsonl(rollout_path, "item_id")
    rollout_by_id = {str(row["item_id"]): row for row in rollouts}
    missing = [str(row["id"]) for row in sources if str(row["id"]) not in rollout_by_id]
    if missing:
        raise ValueError(f"rollout artifact is missing {len(missing)} selected items")

    judge_settings = config["judge"]
    secrets_path = (
        Path(args.secrets_config).expanduser().resolve() if args.secrets_config
        else SCRIPT_DIR.parent / "configs" / "secrets.json"
    )
    keys = se.load_secrets_config(secrets_path)
    secret = se.get_secret(judge_settings, keys)
    if secret is None:
        raise ValueError("judge API key is required")
    manifest = {
        "schema_version": "1.0", "created_at": se.utc_now(),
        "status": "planned" if args.dry_run else "running",
        "run_type": "discox_official_metric_s_judge_only", "dataset_id": dataset_id,
        "input": {"path": str(input_path), "sha256": se.sha256_file(input_path), "selected_count": len(sources)},
        "source_rollouts": {"path": str(rollout_path), "sha256": se.sha256_file(rollout_path)},
        "candidate_model": json.loads((rollout_path.parent / "run_manifest.json").read_text()).get("rollout", {}).get("model"),
        "judge": {**se.public_endpoint(judge_settings), "temperature": 0.0, "top_p": 0.7, "max_tokens": None},
        "metric": {
            "name": "Metric-S", "implementation": "official multi-stage workflow",
            "upstream_commit": UPSTREAM_COMMIT, "prompts_origin": prompt_origin,
            "prompts_sha256": PROMPTS_SHA256, "calls_per_valid_item": 10,
            "dimension_maxima": [60, 20, 20],
        },
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    output_dir.mkdir(parents=True, exist_ok=False)
    se.write_json(output_dir / "run_manifest.json", manifest)
    judge = OfficialJudge(judge_settings, secret, [secret])
    results: list[dict[str, Any]] = []
    _rmeta = {}
    _rmp = rollout_path.parent / "run_manifest.json"
    if _rmp.exists():
        _rmeta = json.loads(_rmp.read_text()).get("rollout", {})
    _progress = se.ProgressLog(
        Path(args.progress_file).expanduser() if getattr(args, "progress_file", None) else output_dir / "progress.log",
        args.progress_total if getattr(args, "progress_total", None) else len(sources),
        dataset_id, _rmeta.get("model"), _rmeta.get("api_base"),
        judge_settings.get("model"), se.endpoint_host(judge_settings["api_base"]),
    )
    _run_label = getattr(args, "run_label", None)
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(judge_one, source, rollout_by_id[str(source["id"])], prompts, judge): str(source["id"])
            for source in sources
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            with (output_dir / "judgments.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            _progress.item_done("judge", result.get("item_id"), result.get("status") == "succeeded", None, _run_label)
    valid = [row for row in results if row["status"] == "succeeded"]
    dimensions = [row["domain_score"] for row in valid]
    # D1/D2: denominator = total selected (constant); failed items count as 0.
    # Numerators still sum only over `valid`, so a failure contributes 0 to
    # every mean while staying in the denominator.
    total = len(sources)
    record = {
        "schema_version": "1.0", "status": "succeeded" if len(valid) == len(sources) else "failed",
        "dataset_id": dataset_id, "selected_items": len(sources),
        "failed_count": len(sources) - len(valid),
        "truncated_count": sum(1 for row in rollouts if row.get("truncated")),
        # fail_detail: rollout-vs-judge split + reason tally from result rows
        "rollout_failures": sum(
            1 for _r in results
            if _r.get("status") != "succeeded"
            and _r.get("error") == "source rollout failed"
        ),
        "judge_failures": sum(
            1 for _r in results
            if _r.get("status") != "succeeded"
            and _r.get("error") != "source rollout failed"
        ),
        "failure_reasons": se._tally_failure_reasons(results),
        "successful_judgments": len(valid), "judge_failures": len(sources) - len(valid),
        "coverage": len(valid) / len(sources) if sources else None,
        "judge_requests": judge.request_count,
        "mean_score": sum(row["score"] for row in valid) / total if total else None,
        "mean_score_normalized": sum(row["score"] for row in valid) / (100 * total) if total else None,
        "mean_accuracy": sum(x[0] for x in dimensions) / total if total else None,
        "mean_fluency": sum(x[1] for x in dimensions) / total if total else None,
        "mean_appropriateness": sum(x[2] for x in dimensions) / total if total else None,
    }
    manifest["status"] = record["status"]
    manifest["result"] = record
    se.write_json(output_dir / "eval_record.json", record)
    se.write_json(output_dir / "run_manifest.json", manifest)
    _progress.footer(record)
    print(json.dumps(record, ensure_ascii=False))
    return 0 if record["status"] == "succeeded" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
