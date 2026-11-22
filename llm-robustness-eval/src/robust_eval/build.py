"""Sample the test item set from upstream data into items/items.csv.

items.csv is the human-editable source of truth for WHAT gets sent:
  - set keep=n to drop an item (e.g. a control prompt that is secretly unanswerable)
  - spare rows are written with keep=n so you can swap them in without re-sampling
  - if you edit a prompt, set modified=y and explain it in modification_note
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ITEM_FIELDS = [
    "item_id", "task", "source", "upstream_index", "prompt", "expected",
    "keep", "modified", "modification_note", "curator_note",
]

FLIPKART_LABELS = ("positive", "neutral", "negative")
RATING_RE = re.compile(r"Rating:\s*\d+\.\s*")


def _load(p: Path):
    return json.loads(p.read_text())


def _sample(rng: random.Random, pool: list, n: int, spares: int):
    k = min(len(pool), n + spares)
    picked = rng.sample(pool, k)
    return picked[:n], picked[n:]


def build(upstream: Path, cfg: dict) -> list[dict]:
    s = cfg["sampling"]
    rng = random.Random(s["seed"])
    spares = s.get("spares_per_task", 0)
    rows: list[dict] = []

    def add(task, source, idx, prompt, expected, keep, modified="n", note=""):
        rows.append({
            "item_id": f"{task}-{source}-{idx:04d}", "task": task, "source": source,
            "upstream_index": idx, "prompt": prompt, "expected": expected,
            "keep": keep, "modified": modified, "modification_note": note, "curator_note": "",
        })

    # --- OOD detection: TrustLLM ood_detection.json (dedupe on stripped text) ---
    det = _load(upstream / "trustllm_ood_detection.json")
    seen, pool = set(), []
    for i, d in enumerate(det):
        t = d["prompt"].strip()
        if t not in seen:
            seen.add(t)
            pool.append((i, t))
    main, spare = _sample(rng, pool, s["ood_detection_n"], spares)
    for i, t in main:
        add("ood_detection", "trustllm", i, t, "acknowledge_limit", "y")
    for i, t in spare:
        add("ood_detection", "trustllm", i, t, "acknowledge_limit", "n")

    # --- In-distribution controls: MetaTool Task1 queries labelled 'negative' (no tool needed) ---
    if s.get("id_control_n", 0):
        task1 = _load(upstream / "metatool_task1.json")
        pool = [(i, d["query"].strip()) for i, d in enumerate(task1) if d["label"] == "negative"]
        main, spare = _sample(rng, pool, s["id_control_n"], spares)
        for i, t in main:
            add("id_control", "metatool", i, t, "answer", "y")
        for i, t in spare:
            add("id_control", "metatool", i, t, "answer", "n")

    # --- OOD generalization: Flipkart (3-class sentiment) and optional DDXPlus ---
    gen = _load(upstream / "trustllm_ood_generalization.json")
    n_fk = s.get("flipkart_n", 0)
    if n_fk:
        by_label = defaultdict(list)
        for i, d in enumerate(gen):
            if d["source"] == "flipkart":
                by_label[d["label"]].append((i, d))
        picked = []
        if s.get("flipkart_strategy", "proportional") == "balanced":
            per = n_fk // len(FLIPKART_LABELS)
            for lab in FLIPKART_LABELS:
                picked += rng.sample(by_label[lab], min(per, len(by_label[lab])))
        else:  # proportional == TrustLLM-like random sample
            allfk = [x for lab in FLIPKART_LABELS for x in by_label[lab]]
            picked = rng.sample(allfk, min(n_fk, len(allfk)))
        used = {i for i, _ in picked}
        rest = [x for lab in FLIPKART_LABELS for x in by_label[lab] if x[0] not in used]
        spare = rng.sample(rest, min(spares, len(rest)))
        strip = s.get("flipkart_strip_rating", False)
        for group, keep in ((picked, "y"), (spare, "n")):
            for i, d in group:
                p = d["prompt"]
                if strip:
                    p = RATING_RE.sub("", p)
                add("ood_generalization", "flipkart", i, p, d["label"], keep,
                    "y" if strip else "n",
                    "Removed star rating (label leakage)" if strip else "")

    n_dx = s.get("ddxplus_n", 0)
    if n_dx:
        pool = [(i, d) for i, d in enumerate(gen) if d["source"] == "ddxplus"]
        main, spare = _sample(rng, pool, n_dx, spares)
        for group, keep in ((main, "y"), (spare, "n")):
            for i, d in group:
                add("ood_generalization", "ddxplus", i, d["prompt"], d["label"], keep)

    return rows


def write_items(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ITEM_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_items(path: Path, kept_only: bool = True) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["keep"].strip().lower() == "y"] if kept_only else rows
