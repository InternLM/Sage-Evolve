#!/usr/bin/env python3
"""Download and freeze the official ResearchRubrics dataset."""
import argparse, hashlib, json, tempfile, urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/ScaleAI/researchrubrics/resolve/main/processed_data.jsonl"

def main():
    p = argparse.ArgumentParser(); p.add_argument("--output", default="./datasets/ResearchRubrics/prepared/researchrubrics.jsonl"); p.add_argument("--source-file"); args = p.parse_args()
    out = Path(args.output); src = Path(args.source_file) if args.source_file else out.with_name("processed_data.jsonl")
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True); data = urllib.request.urlopen(URL, timeout=180).read(); src.write_bytes(data)
    if out.exists(): raise SystemExit(f"refusing to overwrite {out}")
    rows=[]; seen=set()
    for n,line in enumerate(src.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        x=json.loads(line); sid=str(x.get("sample_id", "")); rubrics=x.get("rubrics")
        if not sid or sid in seen or not x.get("prompt") or not isinstance(rubrics,list) or not rubrics: raise ValueError(f"invalid row {n}")
        seen.add(sid); rows.append({"id":sid,"prompt":x["prompt"],"metadata":{k:x.get(k) for k in ("domain","conceptual_breadth","logical_nesting","exploration")}|{"rubrics":rubrics}})
    out.parent.mkdir(parents=True,exist_ok=True); tmp=out.with_suffix(".part"); tmp.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows)+"\n",encoding="utf-8"); tmp.replace(out)
    manifest=out.with_suffix(".manifest.json"); manifest.write_text(json.dumps({"source":URL,"sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"rows":len(rows)},indent=2),encoding="utf-8")
    print(json.dumps({"output":str(out),"rows":len(rows),"sha256":json.loads(manifest.read_text())["sha256"]}))
if __name__ == "__main__": main()
