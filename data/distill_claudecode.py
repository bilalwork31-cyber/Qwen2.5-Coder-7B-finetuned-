"""Collector for the Claude-Code (sub-agent) distillation path — NO API KEY.

Instead of calling the Anthropic API, trajectories are authored by Claude Code
SUB-AGENTS (spawned via the Agent tool with `data/prompts/trajectory_author.md`),
each of which writes one JSON trajectory into `data/staging/`. This script is the
deterministic back half of that loop: it validates, quality-filters (model-free
heuristics in src/schema.py), converts to canonical training messages, and writes
`data/raw/distill_claudecode.jsonl`.

Workflow (driven from a Claude Code session):
  1. Ask the assistant to "generate N trajectories" -> it fan-outs sub-agents,
     each writing data/staging/traj_*.json (see prompts/trajectory_author.md).
  2. Run this collector to filter + fold them into the training mix.
  3. Optionally have a critic sub-agent review borderline ones before re-running.

Run: python data/distill_claudecode.py
     python data/distill_claudecode.py --staging data/staging --min-score 4
"""
from __future__ import annotations

import argparse
import glob as globlib
import os
import sys

import orjson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import schema as S  # noqa: E402
from config import Config  # noqa: E402


def _load_json(path: str) -> dict | None:
    raw = open(path, "rb").read().strip()
    # be defensive: strip ```json fences a sub-agent might have added
    if raw.startswith(b"```"):
        raw = raw.split(b"\n", 1)[-1].rsplit(b"```", 1)[0]
    try:
        return orjson.loads(raw)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", default=None, help="dir of sub-agent JSON files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-score", type=int, default=4)
    args = ap.parse_args()

    cfg = Config.from_env()
    staging = args.staging or os.path.join(cfg.data_dir, "staging")
    out = args.out or os.path.join(cfg.data_dir, "raw", "distill_claudecode.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    files = sorted(globlib.glob(os.path.join(staging, "*.json")))
    if not files:
        raise SystemExit(f"no trajectories in {staging}. Spawn author sub-agents first "
                         f"(see data/prompts/trajectory_author.md).")

    kept, reasons = [], {}
    for fp in files:
        traj = _load_json(fp)
        if not isinstance(traj, dict):
            reasons["unparseable"] = reasons.get("unparseable", 0) + 1
            continue
        ok, score, why = S.heuristic_quality(traj)
        for r in why:
            reasons[r] = reasons.get(r, 0) + 1
        if not ok or score < args.min_score:
            continue
        msgs = S.trajectory_to_messages(traj)
        if not msgs:
            reasons["bad_convert"] = reasons.get("bad_convert", 0) + 1
            continue
        kept.append(S.to_training_example(msgs, {
            "src": "distill_claudecode",
            "kind": traj.get("kind", "?"),
            "lang": traj.get("language", "?"),
            "score": score,
            "file": os.path.basename(fp),
        }))

    with open(out, "wb") as f:
        for r in kept:
            f.write(orjson.dumps(r)); f.write(b"\n")

    print(f"scanned {len(files)} | kept {len(kept)} -> {out}")
    if reasons:
        print("filter notes:", dict(sorted(reasons.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
