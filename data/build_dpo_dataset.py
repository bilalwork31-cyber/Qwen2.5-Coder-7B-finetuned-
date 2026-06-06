"""Build DPO preference pairs (chosen vs rejected) for stage 03.

Two cheap, high-signal sources of pairs — no extra teacher cost beyond what the
distillation loop already produced:

  1. critique-loop pairs: when distill_opus IMPROVED a trajectory, the improved
     version is `chosen` and the original is `rejected`. (Requires running
     distill_opus with --emit-pairs, or we synthesize from kept high vs low.)

  2. self-contrast pairs (default, always available): for a held-out slice of
     SFT prompts, generate a deliberately WORSE response (skips exploration /
     edits without reading / no test run) as `rejected`, keep the gold as
     `chosen`. This directly teaches the agentic discipline we care about.

DPO format (TRL): {"prompt": <messages-up-to-last-user>, "chosen": <text>, "rejected": <text>}
We collapse to text using the tokenizer chat template at train time; here we
store messages + the two final assistant continuations.

Run: python data/build_dpo_dataset.py
"""
from __future__ import annotations

import os
import random
import sys

import orjson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import schema as S  # noqa: E402
from config import Config  # noqa: E402

random.seed(3407)

# Templated "bad agent" patterns -> what a rejected first action looks like.
BAD_FIRST_MOVES = [
    ("edit", "Skips exploration; edits a file it never read."),
    ("write", "Overwrites a file blindly without reading or running tests."),
    ("finish", "Declares done without making any change or running a test."),
]


def _last_user_index(msgs: list[dict]) -> int:
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            return i
    return -1


def make_self_contrast(rec: dict) -> dict | None:
    """Use the gold first assistant action as `chosen`; craft a lazy `rejected`."""
    msgs = rec["messages"]
    ui = _last_user_index(msgs[:3]) if len(msgs) >= 2 else _last_user_index(msgs)
    # prompt = system + first user
    sys_msg = msgs[0]
    user_msg = next((m for m in msgs if m["role"] == "user"), None)
    gold = next((m for m in msgs if m["role"] == "assistant"), None)
    if not (user_msg and gold):
        return None
    prompt = [sys_msg, user_msg]
    chosen = gold.get("content", "") or ""
    # rejected: a plausible-but-bad action that violates the explore-first rule
    tool, why = random.choice(BAD_FIRST_MOVES)
    bad_args = {
        "edit": {"path": "src/main.py", "old_string": "x = 1", "new_string": "x = 2"},
        "write": {"path": "src/main.py", "content": "# rewritten\n"},
        "finish": {"summary": "Done."},
    }[tool]
    rejected = S.assistant_text(
        think="I'll just change the code directly; I don't need to look first.",
        content="",
    )
    rejected_msg = S.assistant_msg(
        think="I'll just change the code directly; I don't need to look first.",
        tool_calls=[S.make_tool_call(tool, bad_args)],
    )
    return {
        "prompt": prompt,
        "chosen_message": gold,
        "rejected_message": rejected_msg,
        "meta": {"kind": "self_contrast", "why": why},
    }


def main():
    cfg = Config.from_env()
    if not os.path.exists(cfg.sft_file):
        raise SystemExit("run build_sft_dataset.py first")

    # 1) critique-loop pairs, if distill emitted them
    pairs: list[dict] = []
    cl = os.path.join(cfg.data_dir, "raw", "distill_pairs.jsonl")
    if os.path.exists(cl):
        with open(cl, "rb") as f:
            for line in f:
                if line.strip():
                    pairs.append(orjson.loads(line))
        print(f"  loaded {len(pairs)} critique-loop pairs")

    # 2) self-contrast from a slice of SFT (prefer agentic buckets)
    sft = []
    with open(cfg.sft_file, "rb") as f:
        for line in f:
            if line.strip():
                sft.append(orjson.loads(line))
    agentic = [r for r in sft if (r.get("meta") or {}).get("src", "").startswith(("swe", "distill"))]
    random.shuffle(agentic)
    need = max(0, cfg.dpo_target_total - len(pairs))
    for rec in agentic[: need]:
        p = make_self_contrast(rec)
        if p:
            pairs.append(p)

    random.shuffle(pairs)
    pairs = pairs[: cfg.dpo_target_total]
    os.makedirs(os.path.dirname(cfg.dpo_file), exist_ok=True)
    with open(cfg.dpo_file, "wb") as f:
        for p in pairs:
            f.write(orjson.dumps(p)); f.write(b"\n")
    print(f"WROTE {len(pairs)} DPO pairs -> {cfg.dpo_file}")


if __name__ == "__main__":
    main()
