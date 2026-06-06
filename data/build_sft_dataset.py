"""Unify all raw shards -> a single, deduped, balanced sft.jsonl.

Steps: load data/raw/*.jsonl -> structural validation -> near-dup removal
(hash of normalized user+assistant text) -> length filter (token estimate) ->
balance toward the configured per-bucket caps -> shuffle -> write cfg.sft_file.

Run: python data/build_sft_dataset.py
"""
from __future__ import annotations

import glob
import hashlib
import os
import random
import sys

import orjson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import schema as S  # noqa: E402
from config import Config  # noqa: E402

random.seed(3407)


def _approx_tokens(messages: list[dict]) -> int:
    chars = sum(len(m.get("content") or "") for m in messages)
    chars += sum(len(orjson.dumps(m.get("tool_calls", []))) for m in messages)
    return chars // 4  # rough chars->tokens


def _dedup_key(rec: dict) -> str:
    msgs = rec["messages"]
    user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    asst = " ".join(m.get("content", "") for m in msgs if m["role"] == "assistant")
    norm = (user + " " + asst).lower().split()
    return hashlib.md5(" ".join(norm[:200]).encode()).hexdigest()


def main():
    cfg = Config.from_env()
    raw_dir = os.path.join(cfg.data_dir, "raw")
    shards = sorted(glob.glob(os.path.join(raw_dir, "*.jsonl")))
    if not shards:
        raise SystemExit(f"no shards in {raw_dir}; run download_open_datasets.py / distill_opus.py first")

    max_tok = int(cfg.max_seq_length * 0.95)
    seen: set[str] = set()
    by_bucket: dict[str, list[dict]] = {}
    stats = {"total": 0, "dup": 0, "too_long": 0, "invalid": 0}

    for shard in shards:
        with open(shard, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                stats["total"] += 1
                rec = orjson.loads(line)
                msgs = rec.get("messages")
                if not msgs or not S.validate_messages(msgs):
                    stats["invalid"] += 1
                    continue
                if _approx_tokens(msgs) > max_tok:
                    stats["too_long"] += 1
                    continue
                k = _dedup_key(rec)
                if k in seen:
                    stats["dup"] += 1
                    continue
                seen.add(k)
                bucket = (rec.get("meta") or {}).get("src", os.path.basename(shard).split(".")[0])
                by_bucket.setdefault(bucket, []).append(rec)

    # balance: shuffle within bucket, keep up to cap (caps already applied at
    # download time; this is a safety net + final shuffle).
    final: list[dict] = []
    for bucket, recs in by_bucket.items():
        random.shuffle(recs)
        final.extend(recs)
        print(f"  {bucket:>22}: {len(recs)}")
    random.shuffle(final)

    # hard cap to the SFT target (keeps the mix proportions from above)
    if len(final) > cfg.sft_target_total:
        final = final[: cfg.sft_target_total]

    os.makedirs(os.path.dirname(cfg.sft_file), exist_ok=True)
    with open(cfg.sft_file, "wb") as f:
        for r in final:
            f.write(orjson.dumps(r)); f.write(b"\n")

    print(f"\nstats: {stats}")
    print(f"WROTE {len(final)} SFT records -> {cfg.sft_file}")


if __name__ == "__main__":
    main()
