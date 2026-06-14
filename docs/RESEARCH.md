# Research & decision log (grounded, mid-2026)

Every architectural choice in this repo traces to a verified fact below. Sources
are linked. Where a figure is uncertain it is flagged.

---

## 1. Why Qwen2.5-Coder-7B/14B (not Qwen3 / 30B-A3B / Qwen3.5)

**Trainability on one 16 GB GPU (Unsloth QLoRA, official min-VRAM table):**

| Size | QLoRA VRAM | Fits one T4 (15 GB usable)? |
|---|---|---|
| 7B/8B | ~5–6 GB | ✅ comfortable at seq 4096 |
| 14B | ~8.5 GB | ✅ "fits comfortably" (Unsloth) at bs=1 |
| 32B | ~26 GB | ❌ |
| 30B-A3B (MoE) | ~17.5 GB | ❌ (also needs on-the-fly 4-bit convert; slow-MoE bug #2582) |

**Deploy (q4_k_m weights):** 7B ≈ 4.5 GB (32k ctx), 14B ≈ 9 GB (8–32k),
30B-A3B ≈ 18 GB → needs **2×T4**. 32B ≈ 20 GB → no.

**T4 has no bf16** (compute 7.5). Qwen3.5/3.6 are bf16-native and Unsloth
explicitly *does not recommend QLoRA* on them (9B bf16-LoRA already needs 22 GB).
→ disqualified for the free tier.

**Proven base:** the strongest open agentic-SFT results (SWE-agent-LM-32B 40.2%,
R2EGym-32B 51%, SWE-HERO-32B ~62%) all build on the **Qwen2.5-Coder** line.

Exact repos:
`Qwen/Qwen2.5-Coder-7B-Instruct`, `Qwen/Qwen2.5-Coder-14B-Instruct`,
`Qwen/Qwen3-Coder-30B-A3B-Instruct` (deploy-only).
Unsloth 4-bit mirrors used in `src/config.py`: `unsloth/Qwen2.5-Coder-7B-Instruct`.

Sources: Unsloth Requirements & Qwen3 tutorial (unsloth.ai/docs), Unsloth Faster-MoE,
issues #2582/#4970/#5178; HF model cards; Kaggle T4×2 announcement.

---

## 2. Datasets (exact repos, license, role)

| Repo | License | Role | Cap |
|---|---|---|---|
| `SWE-bench/SWE-smith-trajectories` | MIT | agentic anchor (→40.2% recipe) | 5000 |
| `nebius/SWE-rebench-openhands-trajectories` | CC-BY-4.0 | bulk resolved trajectories (32k resolved avail.) | 6000 |
| `nvidia/SWE-Hero-openhands-trajectories` | MIT/Apache/BSD | commercial-clean trajectories | 3000 |
| `SWE-Gym/OpenHands-SFT-Trajectories` | MIT | clean curated warmup | 491 |
| `nvidia/OpenCodeReasoning` | CC-BY-4.0 | long-CoT reasoning (R1-distilled) | 3000 |
| `Salesforce/xlam-function-calling-60k` | CC-BY-4.0 (gated) | execution-verified tool calls | 1500 |
| `NousResearch/hermes-function-calling-v1` | Apache-2.0 | multi-turn FC | 1000 |
| `nuprl/EditPackFT` | MIT | instructional code editing | 1000 |
| `m-a-p/Code-Feedback` | Apache-2.0 | execution-feedback debugging | 1000 |

Seed task sources for *self-generated* rollouts (if extending the distill loop):
`nebius/SWE-rebench`, `nebius/SWE-bench-extra` (both CC-BY-4.0, decontaminated vs SWE-bench).

**Never train on:** SWE-bench Verified/Lite, Aider polyglot, LiveCodeBench test
windows, RepoBench test — these are eval only (contamination).

---

## 3. Benchmark baselines (Qwen2.5-Coder Technical Report, arXiv 2409.12186)

| Model | HumanEval | HE+ | MBPP | MBPP+ | LiveCodeBench | Aider | SWE-bench V. |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct | 88.4 | 84.1 | 83.5 | 71.7 | 18.2 | 55.6 | ~low single digits* |
| Qwen2.5-Coder-14B-Instruct | 89.6 | 87.2 | 86.2 | 72.8 | 23.4 | 58.6 | n/r |
| Qwen2.5-Coder-32B-Instruct | 92.7 | 87.2 | 90.2 | 75.1 | 31.4 | 60.9 / 73.7† | ~30 w/ scaffold |
| Qwen3-Coder-30B-A3B-Instruct | — | — | — | — | n/r | ~61 (Aider polyglot) | **51.6** (OpenHands, 100 turns) |

\* un-scaffolded; instruct 7B/14B are not designed as SWE-bench solvers.
† 60.9 = tech-report pass@1; 73.7 = blog's different Aider config.
All meaningful SWE-bench numbers are **with an agent scaffold**.

---

## 4. Expected gains from distillation-QLoRA (honest)

Anchor — **SWE-Lego (arXiv 2601.01426)**, full SFT on ~18k OpenHands trajectories,
OpenHands scaffold:

| Model | SWE-bench V. baseline | after SFT | Δ |
|---|---|---|---|
| Qwen3-8B | 7.6% | **42.2%** (49.6% w/ TTS@16) | +34.6 pp |
| Qwen3-32B | 23.2% | **52.6%** | +29.4 pp |

QLoRA on ~22k captures a *fraction* of full-SFT — budget the lower end:

| Benchmark | Realistic Δ | Why |
|---|---|---|
| **SWE-bench Verified (agentic)** | **+15 to +35 pp** | base lacks the tool/trajectory format; SFT supplies it. The main lever. |
| LiveCodeBench | +2 to +8 pp | reasoning distillation helps modestly |
| Aider Polyglot | +2 to +8 pp | bounded by edit-format teaching |
| HumanEval/+, MBPP/+ | ~0 to +3 pp | saturated — guard against regression |
| RepoBench | ~0 to +3 pp | completion task; agentic SFT rarely moves it |

Gains are **scaffold-dependent** — always report against a fixed eval scaffold.

---

## 5. Eval harness feasibility on Kaggle

| Benchmark | Harness | On Kaggle? |
|---|---|---|
| HumanEval+/MBPP+ | `evalplus/evalplus` | ✅ |
| LiveCodeBench | `LiveCodeBench/LiveCodeBench` | ✅ (pin `--release_version`) |
| RepoBench | `Leolty/repobench` (or our `eval/run_repobench.py`) | ✅ |
| Aider Polyglot | `Aider-AI/aider` + `polyglot-benchmark` | ⚠️ gen ok; scoring wants Docker |
| SWE-bench V./Lite | `SWE-bench/SWE-bench` + `sb-cli` | ⚠️ **gen on Kaggle, score off-Kaggle** (Docker) |

SWE-bench scoring builds per-instance Docker images (~120 GB disk) → not on
Kaggle. Generate predictions with `eval/swebench_agent.py`, score via `sb-cli`
(AWS) or Modal (`run_evaluation --modal true`).

---

## 6. Teacher / distillation economics

Two interchangeable paths (same output format, both fold into the SFT mix):

**Default — Claude Code sub-agents (no API cost beyond the session).** Spawn
sub-agents via the Agent tool with `data/prompts/trajectory_author.md`; each writes
one trajectory JSON to `data/staging/`. `data/distill_claudecode.py` applies a
model-free quality gate (`heuristic_quality`) and converts. Demonstrated end-to-end:
5 trajectories authored → 5 kept after a malformed-JSON retry. Scale in batches
across sessions. Critique/improve can be a second sub-agent pass.

**Optional — Anthropic API (`data/distill_opus.py`), for scale:**
- `claude-opus-4-8` ($5/$25 per MTok) for hard critique/improve; `claude-sonnet-4-6`
  ($3/$15) for bulk generation.
- **Batch API → −50%** on the generation pass; **prompt caching → ~0.1×** on the
  shared instruction prefix; adaptive thinking (`thinking={"type":"adaptive"}`) to
  capture reasoning.

Licensing: open trajectory sets are MIT/CC-BY (Claude-3.7/Qwen-distilled) — fine.
Your *own* Opus outputs: Anthropic ToS restricts training models that **compete
commercially** with Claude. Fine for research/personal; flag before shipping a
commercial competitor.

---

## 7. Open verification gaps (don't over-claim)

- Exact Qwen3-14B LiveCodeBench-v5 and per-size Qwen3 instruct HE+/MBPP+ live in
  report figures — pull from arXiv 2505.09388 PDF before citing publicly.
- "Qwen3.7 Max" appears only in secondary blogs — **unverified**; ignore.
- VRAM numbers are Unsloth stated minimums; add 1–3 GB real-world margin before
  assuming a borderline model fits.
