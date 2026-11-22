"""Download pinned upstream datasets (TrustLLM robustness split + MetaTool Task1).

Pinned to specific commits and verified by SHA-256 so every teammate samples
from byte-identical source data.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import requests

TRUSTLLM_SHA = "c3edca246f39f778f666366c1e30cfdb95b2e43e"
METATOOL_SHA = "35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb"

SOURCES = {
    "trustllm_dataset_zip": {
        "url": f"https://raw.githubusercontent.com/HowieHwong/TrustLLM/{TRUSTLLM_SHA}/dataset/dataset.zip",
        "sha256": "0433f79bc8dc8a5869af253d4a70067eda82f5651b89b7235a0220a8bf775317",
    },
    "metatool_task1": {
        "url": f"https://raw.githubusercontent.com/HowieHwong/MetaTool/{METATOOL_SHA}/dataset/tmp_dataset/Task1.json",
        "sha256": "3b5966d92acb28be4e61c877d9b9c2d4b42a0fe720b925db432bf82441ceefac",
    },
}

ROBUSTNESS_FILES = ["ood_detection.json", "ood_generalization.json", "AdvGLUE.json", "AdvInstruction.json"]


def _get(url: str, expected_sha: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    digest = hashlib.sha256(r.content).hexdigest()
    if digest != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {url}: got {digest}, expected {expected_sha}")
    return r.content


def fetch(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"trustllm_commit": TRUSTLLM_SHA, "metatool_commit": METATOOL_SHA, "files": {}}

    blob = _get(SOURCES["trustllm_dataset_zip"]["url"], SOURCES["trustllm_dataset_zip"]["sha256"])
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            fname = name.rsplit("/", 1)[-1]
            if "robustness/" in name and fname in ROBUSTNESS_FILES:
                data = zf.read(name)
                (out_dir / f"trustllm_{fname}").write_bytes(data)
                manifest["files"][f"trustllm_{fname}"] = hashlib.sha256(data).hexdigest()

    task1 = _get(SOURCES["metatool_task1"]["url"], SOURCES["metatool_task1"]["sha256"])
    (out_dir / "metatool_task1.json").write_bytes(task1)
    manifest["files"]["metatool_task1.json"] = SOURCES["metatool_task1"]["sha256"]

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
