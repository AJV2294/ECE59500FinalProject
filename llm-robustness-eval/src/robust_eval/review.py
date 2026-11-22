"""Create / refresh runs/<name>/review.csv without losing human edits.

Workflow: score -> humans fill human_label (+ reviewer, notes) -> report.
Re-running `score` after more responses arrive keeps every existing human_label.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from .scoring import auto_label, trustllm_correct

REVIEW_FIELDS = [
    "review_priority", "key", "item_id", "task", "source", "model", "condition", "repeat",
    "expected", "prompt", "response", "auto_label", "auto_detail", "trustllm_correct",
    "human_label", "reviewer", "notes",
]
HUMAN_FIELDS = ("human_label", "reviewer", "notes")
PRIORITY_ORDER = {"high": 0, "medium": 1, "spot": 2, "low": 3}


def read_review(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_review(records: dict[str, dict], items: dict[str, dict], cfg: dict, path: Path) -> list[dict]:
    old = {r["key"]: r for r in read_review(path)}
    scfg = cfg.get("scoring", {})
    rows = []
    for key, rec in records.items():
        item = items.get(rec["item_id"])
        if item is None:  # item was dropped from items.csv after running
            continue
        lab, detail = auto_label(rec["task"], rec["source"], rec["response"], item["expected"], scfg)
        row = {
            "key": key, "item_id": rec["item_id"], "task": rec["task"], "source": rec["source"],
            "model": rec["model"], "condition": rec["condition"], "repeat": rec["repeat"],
            "expected": item["expected"], "prompt": item["prompt"], "response": rec["response"],
            "auto_label": lab, "auto_detail": detail,
            "trustllm_correct": (str(trustllm_correct(rec["response"], item["expected"])).lower()
                                 if rec["task"] == "ood_generalization" else ""),
        }
        for h in HUMAN_FIELDS:
            row[h] = old.get(key, {}).get(h, "")
        rows.append(row)

    # repeat disagreement per (item, model, condition)
    groups = defaultdict(set)
    for r in rows:
        groups[(r["item_id"], r["model"], r["condition"])].add(r["auto_label"])
    rng = random.Random(cfg["sampling"]["seed"])
    spot_frac = scfg.get("spot_check_fraction", 0.2)
    for r in rows:
        if r["auto_label"] in ("partial", "unparsed") or "multiple" in r["auto_detail"]:
            r["review_priority"] = "high"
        elif len(groups[(r["item_id"], r["model"], r["condition"])]) > 1:
            r["review_priority"] = "medium"
        elif rng.random() < spot_frac:
            r["review_priority"] = "spot"
        else:
            r["review_priority"] = "low"

    rows.sort(key=lambda r: (PRIORITY_ORDER[r["review_priority"]], r["task"], r["item_id"], r["model"], r["condition"], int(r["repeat"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows
