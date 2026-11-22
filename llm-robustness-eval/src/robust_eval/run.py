"""Run every kept item against every model x condition x repeat; append to JSONL.

Resumable: rows already recorded with status=ok are skipped, so you can Ctrl-C
and re-run. Errors are recorded (status=error) and retried on the next run.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def response_text(raw: dict) -> str:
    """Final answer text with any <think>...</think> reasoning removed."""
    msg = (raw.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or ""
    text = THINK_RE.sub("", text)
    # unterminated think block (truncated reasoning) -> nothing usable after it
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


def key_of(item_id: str, model: str, condition: str, repeat: int) -> str:
    return f"{item_id}|{model}|{condition}|{repeat}"


def load_done(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(r["key"])
    return done


def plan(items: list[dict], cfg: dict) -> list[tuple]:
    jobs = []
    for item in items:
        tcfg = cfg["tasks"][item["task"]]
        for model in cfg["models"]:
            for cond in cfg["conditions"]:
                for rep in range(tcfg.get("repeats", 1)):
                    jobs.append((item, model, cond, rep, tcfg))
    return jobs


def execute(client, items: list[dict], cfg: dict, out: Path, limit: int | None = None, log=print) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    jobs = [j for j in plan(items, cfg) if key_of(j[0]["item_id"], j[1], j[2]["name"], j[3]) not in done]
    if limit:
        jobs = jobs[:limit]
    log(f"{len(done)} already done, {len(jobs)} to run")
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for item, model, cond, rep, tcfg in jobs:
            messages = []
            if cond.get("system"):
                messages.append({"role": "system", "content": cond["system"]})
            messages.append({"role": "user", "content": item["prompt"]})
            params = {}
            if tcfg.get("temperature") is not None:
                params["temperature"] = tcfg["temperature"]
            if tcfg.get("max_tokens"):
                params["max_tokens"] = tcfg["max_tokens"]
            rec = {
                "key": key_of(item["item_id"], model, cond["name"], rep),
                "item_id": item["item_id"], "task": item["task"], "source": item["source"],
                "model": model, "condition": cond["name"], "repeat": rep,
                "messages": messages, "params": params,
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            try:
                res = client.chat(model, messages, params, repeat=rep)
                rec.update(status="ok", response=response_text(res["raw"]), raw=res["raw"],
                           latency_s=res["latency_s"], attempts=res["attempts"],
                           finish_reason=(res["raw"].get("choices") or [{}])[0].get("finish_reason"))
            except Exception as e:  # record and keep going
                rec.update(status="error", error=repr(e))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            log(f"[{n}/{len(jobs)}] {rec['status']:5} {rec['key']}")
    return n


def load_latest(path: Path) -> dict[str, dict]:
    """Latest ok record per key (later lines win)."""
    if not path.exists():
        raise SystemExit(f"{path} not found - run `robust-eval run` first (same run_name / --dry-run flag)")
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok":
                out[r["key"]] = r
    return out
