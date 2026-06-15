# Qwen-Coder-Agent (QCA)

**An agentic coding model trained end-to-end on a single free GPU, and served into a real coding harness.**

QCA is a research-grade pipeline that distills Claude Opus reasoning and agent
trajectories into `Qwen2.5-Coder-7B-Instruct` via QLoRA, exports it to GGUF, and
serves it through an OpenAI-compatible endpoint that plugs directly into
[OpenCode](https://opencode.ai). The entire training run fits inside Kaggle's
free tier (2× T4, 16 GB each), and the deployed model drives a live agent loop —
exploring a repository, reading files, running tests, and editing source.

This repository is the complete record: data construction, training, evaluation,
quantized export, serving, and the integration layer that makes a 7B model behave
as an agent inside a production harness.

---

## Positioning

A 7B model on consumer-grade hardware will not match a frontier model on
SWE-bench, and this project does not pretend otherwise. The thesis is narrower
and defensible: **the highest-leverage capability you can add to a small open
coder under a 16 GB budget is agentic behaviour** — the explore, reproduce,
fix, verify loop — and that behaviour is learnable from trajectory-level
supervised fine-tuning.

Standard code-completion benchmarks (HumanEval, MBPP) are saturated for modern
Qwen coders and are used here strictly as regression guards. The work targeted,
and demonstrated, transfer of genuine tool-using agentic behaviour — not leaderboard
points on saturated suites.

---

## Architecture

The system spans two environments: training and export run on Kaggle GPUs;
serving and integration run locally and connect to a Kaggle-hosted inference
session.

```
  ┌──────────────────────── Kaggle (2x T4, free tier) ────────────────────────┐
  │                                                                            │
  │   Open trajectory datasets ─┐                                              │
  │   Opus / Claude distillation ─┤──▶  SFT + DPO corpus  ──▶  QLoRA (Unsloth) │
  │   (explore→fix→verify traces) ┘                              │ fp16, nf4   │
  │                                                              ▼             │
  │                                              LoRA adapters + merged fp16   │
  │                                                              │             │
  │                                                              ▼             │
  │                                                   GGUF export (q4_k_m)     │
  │                                                              │             │
  │                                  llama.cpp server (OpenAI API, n_ctx 32768)│
  │                                                              │             │
  └──────────────────────────────────────────────────────────┼─────────────┘
                                                                 │ Cloudflare tunnel
                                                                 ▼
  ┌──────────────────────────── Local workstation ──────────────────────────┐
  │                                                                          │
  │   OpenCode (Build agent)  ◀──▶  qca_shim (translation proxy)  ──▶  tunnel │
  │                                  · normalizes message format             │
  │                                  · converts bare-JSON tool calls         │
  │                                    into OpenAI tool_calls                 │
  │                                  · clamps context / output budgets        │
  │                                                                          │
  └──────────────────────────────────────────────────────────────────────────┘
```

The translation proxy (`notebooks/qca_shim.py`) is what makes the model usable in
a harness it was not natively shaped for. It is a dependency-free Python service
that reconciles three impedance mismatches between the model's output and
OpenCode's expectations — described under [Integration](#integration).

---

## Model and training

| Property | Value |
|---|---|
| Base | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| Method | QLoRA (Unsloth), 4-bit nf4, fp16 compute |
| LoRA | r = 32, alpha = 64, all seven linear projections |
| Sequence length | 4096, sample packing enabled |
| Schedule | 2 epochs, cosine, lr 2e-4, effective batch 16 |
| Loss masking | assistant turns only (reasoning and tool calls) |
| Hardware | 2× NVIDIA T4 (Kaggle), no bf16 (compute 7.5) |
| Export | GGUF q4_k_m (~4.5 GB), serves at 32k context on a single T4 |

Training converged at a final loss of 0.29 over roughly 2.7 hours, peaking at
9.2 GB of VRAM — comfortably inside the free-tier envelope, with headroom for
larger context or batch.

Full rationale for every decision — base-model selection, why fp16 over bf16 on
T4, dataset licensing, VRAM math — is documented in
[`docs/RESEARCH.md`](docs/RESEARCH.md).

---

## Data strategy

The corpus is engineered so that the majority of samples are complete agent
trajectories rather than isolated completions, because trajectory supervision is
what moves agentic capability.

- **Open, permissively licensed trajectories** form the bulk: SWE-smith,
  SWE-rebench, SWE-Hero, OpenHands SFT, OpenCodeReasoning, and function-calling
  sets (xLAM, Hermes). Licenses are MIT / Apache / CC-BY; evaluation sets are
  never trained on.
- **Targeted distillation** spends teacher budget only on the failure modes the
  open sets miss: the project's exact tool/terminal harness, repository
  exploration strategy, and dense reasoning traces. Two interchangeable paths are
  implemented — Claude Code sub-agents (no API key required) and a batched,
  cache-optimized Anthropic API loop.

Every trajectory follows a canonical schema (`src/schema.py`): a tool catalog in
the system message, a task, then alternating assistant reasoning / tool calls and
tool results, terminating in an explicit `finish`. A model-free quality filter
enforces the discipline that matters — explore before editing, reproduce before
fixing, verify before finishing.

---

## Results

**Regression guard — HumanEval+ (base vs. fine-tuned).** Flat, as intended; the
agentic objective did not degrade single-shot coding.

| Metric | Base | Fine-tuned |
|---|---|---|
| HumanEval | 83.5 | 82.9 |
| HumanEval+ | 77.4 | 78.0 |

**Agentic behaviour — planted-bug repository, live tool loop.** Given a failing
test in a small repository, the fine-tuned model performs the textbook loop:
list, read the source, read the test, run the suite to reproduce the failure,
apply a minimal source fix, and re-run to confirm. The base model, by contrast,
games the check by editing the test rather than the source. The fine-tune learned
to fix the cause, not the symptom.

**End-to-end, in a real harness.** Served from Kaggle and driven through OpenCode,
the model executes multi-step agentic tasks — including dispatching a sub-agent
and returning a structured implementation plan — over a live tool interface.

These are qualitative, single-instance probes, not a full SWE-bench score (which
requires a Docker harness run off-Kaggle). They are reported as such.

---

## Integration

OpenCode speaks the OpenAI tool-calling protocol; the fine-tuned model, shaped by
its training schema, does not speak it natively. `qca_shim.py` is a small,
zero-dependency proxy that sits between them and resolves the gaps discovered in
practice:

1. **Tool-call format.** The model emits tool calls as bare JSON in the message
   content (`{"name": ..., "arguments": ...}`), not as the structured
   `tool_calls` array OpenCode requires. The shim parses the former and re-emits
   the latter, for both streaming and non-streaming responses.
2. **Message normalization.** Harness clients send message content as arrays of
   typed parts and assistant tool-call messages with null content; the underlying
   server requires plain strings. The shim flattens and coerces both.
3. **Budget control.** The shim clamps oversized completion requests and is paired
   with explicit context limits so the agent loop stays within the served window.

The upstream URL is hot-reloaded from a file, so a rotated tunnel requires no
restart and no edit to the harness configuration. The result is a fixed local
endpoint that the model can drive as a first-class provider.

---

## Quickstart

**Train and export (Kaggle, GPU T4 x2).**

```
notebooks/00_preflight.py     # tiny end-to-end dry run; must pass before scaling
notebooks/01_data_prep.py     # build SFT/DPO corpus from open sets + distillation
notebooks/02_train_qlora.py   # QLoRA SFT -> adapters + merged fp16
notebooks/03_dpo.py           # optional preference tuning
notebooks/04_eval.py          # EvalPlus / agentic probes / prediction generation
notebooks/05_export_gguf.py   # quantized GGUF export
```

A single self-contained variant, `notebooks/kaggle_allinone.py`, runs the full
chain end to end for reproduction.

**Serve and connect (Kaggle session + local OpenCode).**

```
# On Kaggle (interactive GPU session):
notebooks/kaggle_serve.py     # llama.cpp OpenAI server + Cloudflare tunnel

# Locally:
python notebooks/qca_shim.py  # translation proxy on 127.0.0.1:8787
echo <tunnel-url> > ~/.qca_upstream
# Point OpenCode at http://127.0.0.1:8787/v1 (see deploy/opencode.md)
```

---

## Limitations

Stated plainly, because they define the honest envelope of the result:

- **Capability ceiling.** A 7B model fine-tuned on a modest corpus reliably
  performs focused, single-file agentic work. Scaffolding a large multi-file
  project in one session is at the edge of its competence and not yet dependable.
- **Schema generalization.** When presented with an unfamiliar tool set, the model
  can default to tool formats memorized during pretraining. Aligning training to
  the exact deployment schema is the principled fix and the next training target.
- **Evaluation depth.** Agentic results here are qualitative probes; a full
  SWE-bench Verified run (Dockerized, off-Kaggle) is the rigorous next measurement.

---

## Roadmap

- A second training round on the deployment tool schema, weighted toward complete
  multi-file build trajectories.
- Dockerized SWE-bench Verified scoring for a defensible headline number.
- Test-time-compute and retrieval extensions, in service of the broader goal:
  pushing frontier-level behaviour onto constrained hardware through better
  training and serving rather than more parameters.

---

## Repository layout

```
src/         config.py, schema.py        central config; canonical tool/chat schema
data/        dataset download, distillation (API + Claude Code), corpus builders
notebooks/   00..05 pipeline stages; kaggle_allinone, kaggle_serve, qca_shim
eval/        agent loop and benchmark harness helpers
deploy/      OpenCode integration, llama.cpp serve script, Ollama Modelfile
docs/        RESEARCH.md — grounded model/dataset/benchmark research and sources
```

Begin with [`docs/RESEARCH.md`](docs/RESEARCH.md) for the reasoning behind the
design, then follow the Quickstart.

---

## Acknowledgements

Built on Qwen2.5-Coder (Alibaba), Unsloth, llama.cpp, and the open SWE-trajectory
datasets cited in the research notes. Reasoning and agent-trajectory distillation
use Anthropic's Claude. Evaluation suites are used for measurement only and are
never included in training data.
