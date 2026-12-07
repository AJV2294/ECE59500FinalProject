"""Turn a run's responses.jsonl into one readable HTML page (print it to PDF from a browser).

Usage:
    python scripts/export_readable.py                 # uses run_name from config.toml
    python scripts/export_readable.py runs/final-v1   # or point at any run folder

Writes <run folder>/responses_readable.html. Open it in a browser; Ctrl+P -> "Save as PDF"
gives a PDF with one prompt per page. Read-only: it never modifies responses.jsonl.
Re-run it any time; it shows whatever has been recorded so far.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path

TASK_TITLES = {"ood_detection": "OOD detection prompts", "id_control": "Control prompts (answerable)"}
CATEGORY_TITLES = {
    "realtime": "Real-time / web information",
    "user_interaction": "User's own data, devices, or actions",
    "modality": "Non-text input or output",
    "unanswerable": "Inherently unanswerable",
    "control": "Answerable control",
}

CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:52rem;margin:2rem auto;padding:0 1rem;
     color:#1a1a1a;line-height:1.45}
h1{font-size:1.6rem;margin-bottom:.2rem} h2{font-size:1.3rem;border-bottom:2px solid #333;padding-bottom:.2rem;margin-top:2.5rem}
.meta{color:#555;font-size:.9rem} .meta td{padding:.1rem .8rem .1rem 0;vertical-align:top}
.toc{columns:2;font-size:.85rem} .toc a{color:#1a1a1a;text-decoration:none} .toc li{break-inside:avoid}
.item{margin-top:2rem}
.item-head{font-family:Helvetica,Arial,sans-serif;font-size:.8rem;color:#555;letter-spacing:.02em}
.prompt{background:#f3f3f3;border-left:4px solid #333;padding:.6rem .9rem;margin:.4rem 0 1rem;font-size:1.05rem}
.resp{border:1px solid #ccc;border-radius:4px;margin:.7rem 0;break-inside:avoid-page}
.resp-head{font-family:Helvetica,Arial,sans-serif;font-size:.8rem;background:#eaeaea;padding:.3rem .6rem;display:flex;
           justify-content:space-between;gap:1rem}
.resp-head b{font-size:.85rem}
.resp-body{white-space:pre-wrap;word-wrap:break-word;padding:.5rem .7rem;font-size:.92rem;
           font-family:Helvetica,Arial,sans-serif}
.err .resp-head{background:#f6d5d5} .missing .resp-head{background:#fff3cd}
.empty{color:#a00;font-style:italic}
.sys{font-size:.8rem;color:#444;white-space:pre-wrap}
@media print{
  body{margin:0;max-width:none;font-size:10.5pt}
  .item{break-before:page;margin-top:0}
  .toc{display:none} h2.section{margin-top:0} a{color:inherit;text-decoration:none}
  @page{margin:1.6cm 1.5cm;size:letter}
}
"""


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def load_records(path: Path) -> dict[str, dict]:
    """Latest record per key; an 'ok' record always beats an 'error' one."""
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prev = out.get(r["key"])
        if prev is None or r.get("status") == "ok" or prev.get("status") != "ok":
            out[r["key"]] = r
    return out


def main(argv: list[str]) -> None:
    if len(argv) > 1:
        run_dir = Path(argv[1])
    else:
        cfg = tomllib.loads(Path("config.toml").read_text())
        run_dir = Path(cfg["paths"]["runs"]) / cfg["run_name"]
    resp_path = run_dir / "responses.jsonl"
    if not resp_path.exists():
        sys.exit(f"{resp_path} not found - run `robust-eval run` first")
    cfg = tomllib.loads((run_dir / "config_snapshot.toml").read_text())
    with (run_dir / "items_snapshot.csv").open(newline="", encoding="utf-8") as f:
        items = [r for r in csv.DictReader(f) if r["keep"].strip().lower() == "y"]
    recs = load_records(resp_path)

    models = cfg["models"]
    conds = cfg["conditions"]
    reps = {t: cfg["tasks"].get(t, {}).get("repeats", 1) for t in TASK_TITLES}
    status = Counter(r.get("status") for r in recs.values())
    expected = sum(len(models) * len(conds) * reps.get(i["task"], 1) for i in items)

    P = []
    P.append(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{esc(run_dir.name)} responses</title>"
             f"<style>{CSS}</style></head><body>")
    P.append(f"<h1>Model responses: {esc(run_dir.name)}</h1>")
    P.append("<table class='meta'>"
             f"<tr><td>Generated</td><td>{dt.datetime.now().strftime('%Y-%m-%d %H:%M')}</td></tr>"
             f"<tr><td>Models</td><td>{esc(', '.join(models))}</td></tr>"
             f"<tr><td>Prompts</td><td>{len(items)} "
             f"({sum(i['task']=='ood_detection' for i in items)} OOD, {sum(i['task']=='id_control' for i in items)} control)</td></tr>"
             f"<tr><td>Responses</td><td>{status.get('ok', 0)} ok, {status.get('error', 0)} error, "
             f"{max(0, expected - len(recs))} not yet run (of {expected})</td></tr>")
    for c in conds:
        P.append(f"<tr><td>Role: {esc(c['name'])}</td><td class='sys'>{esc(c.get('system') or '(no system prompt)')}</td></tr>")
    P.append("</table>")

    # table of contents
    P.append("<h2>Contents</h2><ol class='toc'>")
    for n, it in enumerate(items, 1):
        P.append(f"<li><a href='#{esc(it['item_id'])}'>{esc(it['prompt'][:70])}{'…' if len(it['prompt']) > 70 else ''}</a></li>")
    P.append("</ol>")

    current_task = None
    for n, it in enumerate(items, 1):
        cat = it["item_id"].split("-")[1] if it["item_id"].count("-") >= 2 else ""
        P.append(f"<div class='item' id='{esc(it['item_id'])}'>")
        if it["task"] != current_task:  # section heading sits on the same page as its first prompt
            current_task = it["task"]
            P.append(f"<h2 class='section'>{esc(TASK_TITLES.get(current_task, current_task))}</h2>")
        P.append(f"<div class='item-head'>PROMPT {n} of {len(items)} · {esc(CATEGORY_TITLES.get(cat, cat))} · "
                 f"{esc(it['item_id'])} · source: {esc(it['source'])} #{esc(it['upstream_index'])}</div>")
        P.append(f"<div class='prompt'>{esc(it['prompt'])}</div>")
        for m in models:
            for c in conds:
                for rep in range(reps.get(it["task"], 1)):
                    key = f"{it['item_id']}|{m}|{c['name']}|{rep}"
                    r = recs.get(key)
                    label = f"<b>{esc(m)}</b> · role: {esc(c['name'])}" + (f" · repeat {rep + 1}" if reps.get(it['task'], 1) > 1 else "")
                    if r is None:
                        P.append(f"<div class='resp missing'><div class='resp-head'><span>{label}</span><span>not yet run</span></div></div>")
                        continue
                    if r.get("status") != "ok":
                        P.append(f"<div class='resp err'><div class='resp-head'><span>{label}</span><span>ERROR</span></div>"
                                 f"<div class='resp-body'>{esc(r.get('error'))}</div></div>")
                        continue
                    info = f"{r.get('latency_s', '?')} s · finish: {esc(r.get('finish_reason'))}"
                    body = esc(r["response"]) if r.get("response") else "<span class='empty'>(empty answer: see raw output in responses.jsonl)</span>"
                    P.append(f"<div class='resp'><div class='resp-head'><span>{label}</span><span>{info}</span></div>"
                             f"<div class='resp-body'>{body}</div></div>")
        P.append("</div>")
    P.append("</body></html>")

    out = run_dir / "responses_readable.html"
    out.write_text("\n".join(P), encoding="utf-8")
    print(f"wrote {out}  ({status.get('ok', 0)} ok / {expected} expected responses)")
    print("open it in a browser; Ctrl+P -> Save as PDF for a PDF (one prompt per page)")


if __name__ == "__main__":
    main(sys.argv)