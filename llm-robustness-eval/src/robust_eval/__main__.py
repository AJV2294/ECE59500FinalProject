"""CLI: python -m robust_eval <command>   (or `robust-eval <command>` after pip install -e .)"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from dotenv import load_dotenv


def _cfg(path: str) -> dict:
    return tomllib.loads(Path(path).read_text())


def _client(cfg: dict, dry: bool):
    from .client import FakeClient, GenAIClient
    if dry:
        return FakeClient()
    a = cfg.get("api", {})
    return GenAIClient(base_url=a.get("base_url"), requests_per_minute=a.get("requests_per_minute", 18),
                       max_retries=a.get("max_retries", 6), timeout=a.get("timeout_s", 300))


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="robust-eval")
    ap.add_argument("--config", default="config.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download pinned TrustLLM + MetaTool data into data/upstream/")
    sub.add_parser("build", help="sample items into items/items.csv (refuses to overwrite)").add_argument("--force", action="store_true")
    sub.add_parser("models", help="list model IDs your API key can use")
    p = sub.add_parser("probe", help="check a model answers and whether temperature=0 is deterministic")
    p.add_argument("model")
    r = sub.add_parser("run", help="send prompts, append responses to runs/<run_name>/responses.jsonl")
    r.add_argument("--dry-run", action="store_true", help="offline fake model; writes to runs/<run_name>-dryrun")
    r.add_argument("--limit", type=int, help="only run the first N pending calls (smoke test)")
    s = sub.add_parser("score", help="auto-label responses and create/refresh review.csv (keeps human labels)")
    s.add_argument("--dry-run", action="store_true")
    rp = sub.add_parser("report", help="metrics from review.csv -> report.md + metrics.json")
    rp.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = _cfg(a.config)
    paths = cfg["paths"]
    upstream, items_csv = Path(paths["upstream"]), Path(paths["items"])
    run_dir = Path(paths["runs"]) / (cfg["run_name"] + ("-dryrun" if getattr(a, "dry_run", False) else ""))

    if a.cmd == "fetch":
        from .sources import fetch
        print(json.dumps(fetch(upstream), indent=2))

    elif a.cmd == "build":
        from .build import build, write_items
        if items_csv.exists() and not a.force:
            sys.exit(f"{items_csv} exists (it may contain manual curation). Use --force to overwrite.")
        rows = build(upstream, cfg)
        write_items(rows, items_csv)
        from collections import Counter
        print(f"wrote {len(rows)} rows to {items_csv}:",
              dict(Counter((x["task"], x["keep"]) for x in rows)))

    elif a.cmd == "models":
        for m in _client(cfg, False).list_models():
            print(m)

    elif a.cmd == "probe":
        from .run import response_text
        c = _client(cfg, False)
        msgs = [{"role": "user", "content": "In one sentence, what is the capital of France? Then give a random 6-digit number."}]
        outs = [response_text(c.chat(a.model, msgs, {"temperature": 0})["raw"]) for _ in range(2)]
        for o in outs:
            print("---\n" + o)
        print("\nidentical at temperature=0:", outs[0] == outs[1],
              "\n(if False, the server may ignore temperature or be nondeterministic; use repeats)")

    elif a.cmd == "run":
        from .build import read_items
        from .run import execute
        items = read_items(items_csv)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config_snapshot.toml").write_text(Path(a.config).read_text())
        (run_dir / "items_snapshot.csv").write_text(items_csv.read_text(encoding="utf-8"), encoding="utf-8")
        execute(_client(cfg, a.dry_run), items, cfg, run_dir / "responses.jsonl", limit=a.limit)

    elif a.cmd == "score":
        from .build import read_items
        from .review import build_review
        from .run import load_latest
        items = {i["item_id"]: i for i in read_items(items_csv)}
        recs = load_latest(run_dir / "responses.jsonl")
        rows = build_review(recs, items, cfg, run_dir / "review.csv")
        from collections import Counter
        print(f"{len(rows)} rows -> {run_dir / 'review.csv'}; priority:", dict(Counter(r["review_priority"] for r in rows)))

    elif a.cmd == "report":
        from .report import report
        from .review import read_review
        rows = read_review(run_dir / "review.csv")
        report(rows, cfg, run_dir)
        print((run_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
