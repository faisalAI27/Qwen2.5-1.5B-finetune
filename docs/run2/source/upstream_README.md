# Small-Scale s1: Test-Time Scaling with Budget Forcing on Qwen2.5-1.5B

> **Run 2.** We fine-tune **Qwen2.5-1.5B-Instruct** with the *s1* recipe (5 epochs on the s1K reasoning traces) and then measure, on all 500 MATH-500 problems, how **budget forcing** changes accuracy and cost. Budget forcing has two forms: cutting the model's thinking off at a fixed token budget, or extending it by appending `Wait`. Every intervention is applied to the *same* saved reasoning trace, so all comparisons are paired, question by question.

| | |
|---|---|
| **Notebook** | [`run2_s1_training_evaluation.ipynb`](run2_s1_training_evaluation.ipynb), self-contained (all code and manifests are embedded and checksummed) |
| **Report** | [`NLP_Project_Report.pdf`](NLP_Project_Report.pdf): full write-up with figures and statistics |
| **Base model** | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) @ `989aa79` |
| **Training data** | [`simplescaling/s1K`](https://huggingface.co/datasets/simplescaling/s1K) @ `278d72b`: 896 train / 100 dev / 4 excluded |
| **Benchmark** | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) @ `6e4ed1a`, test split, 500 problems |
| **Reference paper** | Muennighoff et al., *s1: Simple test-time scaling*, 2025 ([arXiv:2501.19393](https://arxiv.org/abs/2501.19393v1)) |
| **Hardware target** | One NVIDIA RTX A2000 12 GB (BF16, Ampere+), Linux / WSL2 |
| **Stack** | PyTorch 2.9.0 + PEFT 0.17.1 (training) · vLLM 0.11.2 (generation) · math-verify 0.9.0 (grading) |
| **Status** | ✅ **Complete** (13 Dec 2026, run `s1-run2-seed42-full-fp32merge`, 17.3 h). Format gate passed naturally. |

### TL;DR

At 1.5B parameters, s1-style training teaches the reasoning **format** but **not better accuracy**. The fine-tuned model scores **41.2%** on MATH-500, statistically the same as the untrained model in the same format (**41.8%**; Δ −0.6 pp, 95% CI [−5.6, +4.4]). It is well below the untrained model given a plain chain-of-thought prompt (**56.6%**). Capping thinking at ≥ 1,024 tokens costs nothing and saves ~72% of tokens, and `Wait` extension has no effect. The main failure: **63% of fine-tuned outputs never stop thinking** before the 8,192-token cap.

---

## Table of contents

1. [Motivation and research questions](#1-motivation-and-research-questions)
2. [Background: s1 and budget forcing](#2-background-s1-and-budget-forcing)
3. [Experimental design](#3-experimental-design)
4. [Pipeline](#4-pipeline)
5. [Results](#5-results)
6. [Discussion](#6-discussion)
7. [Reproducing the run](#7-reproducing-the-run)
8. [Outputs (`results.zip`)](#8-outputs-resultszip)
9. [Rigor and integrity safeguards](#9-rigor-and-integrity-safeguards)
10. [Differences from the s1 paper](#10-differences-from-the-s1-paper)
11. [Limitations and deviations](#11-limitations-and-deviations)
12. [Repository layout](#12-repository-layout)
13. [References](#13-references)

---

## 1. Motivation and research questions

The s1 paper showed that a **32B** model fine-tuned on only **1,000** curated reasoning traces, combined with a simple decoding-time control called *budget forcing*, scales its accuracy with test-time compute. This project asks whether that recipe still works at a much smaller scale, **1.5B parameters on a single 12 GB consumer GPU**, and measures the accuracy/compute trade-off carefully, with paired statistics.

| # | Research question | Answered by |
|---|---|---|
| **RQ1** | Does s1-style SFT improve MATH-500 accuracy over the same base model prompted directly (A) or with chain-of-thought (B)? | `C` vs `A`, `B` |
| **RQ2** | With the reasoning format held fixed, how much of the gain comes from *training* rather than from the prompt format? | `B2_C → C`, `B2_D1024 → D1024` (matched base-vs-adapted controls) |
| **RQ3** | **Budget forcing, truncation:** how does accuracy fall as thinking is capped at 256 / 512 / 1,024 / 2,048 tokens, and how many tokens does each cap save? | `C` vs `D256 … D2048` |
| **RQ4** | **Budget forcing, extension:** does suppressing the end of thinking and appending `Wait` (once or twice) rescue wrong answers, as s1 reports for larger models? | `C` vs `E1`, `E2` |
| **RQ5** | How do the learned reasoning format and held-out loss develop across the 5 epochs? | Per-epoch dev NLL and dev format metrics |

---

## 2. Background: s1 and budget forcing

**s1 training format.** Each s1K example is rendered with the Qwen chat template as

```
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
<|im_start|>think
{reasoning trace}
<|im_start|>answer
Answer: {attempt}<|im_end|>
```

The model is trained on the complete assistant turn (prompt tokens masked with `-100`), so it learns to think inside a `think` block and then switch to an `answer` block by itself.

**Budget forcing** controls test-time compute at decoding time, without retraining:

- **Truncate (cap):** once the thinking reaches *N* tokens, stop it and force the answer header `\n<|im_start|>answer\n`, so the model must answer now.
- **Extend (Wait):** when the model tries to stop thinking, drop the stop token, append `\nWait`, and let it keep reasoning, which often makes it re-check its work.

---

## 3. Experimental design

### 3.1 Data and contamination control

| Split | Rows | Notes |
|---|---:|---|
| s1K original | 1,000 | Byte-verified parquet (SHA-256 pinned) |
| **Train** | **896** | 5,066,380 input tokens and 4,926,536 supervised targets per epoch |
| **Dev (held out)** | **100** | Exactly 555,371 supervised target tokens, used for NLL and the format gate |
| Excluded | 4 | Overlap with MATH-500 (see below) |
| **MATH-500 test** | **500** | Downloaded **only after** the format gate passes; question hashes are checked against a frozen manifest |

The four excluded s1K rows duplicate or nearly duplicate MATH-500 test problems:

| s1K id | MATH-500 id | Reason |
|---|---|---|
| `s1k-0081-10cffa339e5e` | `test/intermediate_algebra/1849.json` | Identical question |
| `s1k-0124-b45987b898e8` | `test/intermediate_algebra/1411.json` | Same question, whitespace/punctuation only (token similarity 1.0) |
| `s1k-0181-34c785ee4d2f` | `test/intermediate_algebra/558.json` | Identical question |
| `s1k-0498-dfdb7eb862b7` | `test/intermediate_algebra/1063.json` | Same recurrence and initial value, a different target quantity (excluded conservatively) |

The longest of the 996 retained examples (9,109 tokens) fits within the 9,216-token training context, so **no example is truncated or dropped**. The train/dev split is frozen from run 1 (split seed 42) and is independent of the training `SEED`.

### 3.2 Training recipe

| Setting | Value |
|---|---|
| Method | **LoRA** (default on 12 GB; full fine-tuning needs ~25 GB VRAM) |
| LoRA | r = 64, α = 128 (α/r = 2), dropout 0.05, no bias, `all-linear` (q/k/v/o and gate/up/down in all 28 decoder layers; embeddings and LM head frozen) |
| Trainable parameters | **73,859,072** (≈ 4.8 % of 1.54 B), confirmed from `metrics/epoch-5.json` |
| Base precision | Non-quantized BF16 base; FP32 adapter/master weights and optimizer state; BF16 autocast forward |
| Epochs / updates | 5 epochs × 56 updates = **280 optimizer updates** (~25.3 M training tokens in total) |
| Effective batch | 16 (micro-batch 1 × gradient accumulation 16, no padding) |
| Batching | Deterministic length-grouped windows (shuffle → 128-row blocks sorted by length → 16-row windows → shuffle), reseeded each epoch |
| Optimizer | AdamW, β = (0.9, 0.95), ε = 1e-8, weight decay 1e-4 |
| Learning rate | 1e-4 (LoRA) / 1e-5 (full mode), 14-update linear warm-up, cosine decay to 0 at update 280 |
| Loss | Mean over supervised tokens across the 16-example window; vocabulary projection checkpointed in 128-token chunks to avoid 9K × 152K logit tensors |
| Stability | Gradient clipping 1.0, TF32 disabled, non-reentrant gradient checkpointing, PyTorch SDPA attention |
| Primary model | **Fixed in advance at epoch 5.** No checkpoint is selected using test scores |

After each epoch the LoRA adapter is **merged into a dense BF16 export**, which vLLM serves. The merge is verified on 3 dev prompts × 16 positions with full-vocabulary logits, in two steps:

1. **FP32 merge check:** the adapter is merged in FP32 and compared with the exact FP32 base + adapter reference (atol 0.05, rtol 1e-3). This is what detects a broken merge.
2. **BF16 cast check:** the merged model is cast to BF16 and must agree with the FP32 reference on ≥ 90 % of top-1 predictions. The untrained base model scores ~60 % on this check, so a lost adapter fails.

> The original check (BF16 vs BF16, atol 0.25, ≥ 95 % argmax agreement) could never pass. BF16 arithmetic alone moves this model's logits by ~5, so the first run halted after epoch 1 even though the merge was correct. See [§11](#11-limitations-and-deviations).

### 3.3 Evaluation conditions (11 × 500 = 5,500 generations)

All decoding is **greedy** (temperature 0) in BF16 with vLLM, using prefix caching, chunked prefill and a 16,384-token context.

| Condition | Model | Prompt / format | Thinking control | Token budget |
|---|---|---|---|---|
| **A** | Base | Qwen system prompt + *"Give only the final answer … `Final answer: \boxed{}`"* | none (direct answer) | 9,728 total |
| **B** | Base | Qwen system prompt + *"Solve the problem step by step … `Final answer: \boxed{}`"* | none (plain CoT) | 9,728 total |
| **B2_C** | Base | s1 format (`<\|im_start\|>think`) | natural stop | 8,192 think + 1,536 answer |
| **B2_D1024** | Base | s1 format | B2_C trace cut at 1,024 | 1,024 think + 1,536 answer |
| **C** | **Adapted (ep. 5)** | s1 format | **natural stop, the reference trace** | 8,192 think + 1,536 answer |
| **D256 / D512 / D1024 / D2048** | Adapted | s1 format | **C's saved trace truncated** at *N* tokens, then the answer header is forced | *N* think + 1,536 answer |
| **E1 / E2** | Adapted | s1 format | **C's saved trace extended**: up to 1 / 2 `\nWait` injections at genuine stops | ≤ 8,192 cumulative think + 1,536 answer |

Accounting rules:

- **D and E never re-generate the reasoning prefix.** They load C's saved token IDs and a prefix-equality check is enforced, so any accuracy difference is caused by the intervention alone. If C stopped before reaching *N*, D's prefix is identical to C's and only the answer is re-generated.
- Emitted stop tokens count against the thinking budget. Injected control tokens (`Wait`, the answer header) count against the 12,288-token **absolute ceiling** but not against the model-generated totals.
- **Logical cost** charges D/E for the reused C tokens and time; incremental work is also reported separately.
- Each (question, condition) pair has a **900 s** timeout, which includes the reused C time.
- **No answer label is injected.** If the model emits `<|im_start|>` itself, it must complete `answer\n` on its own, and that counts as a *natural delimiter*. Otherwise the structural header alone is injected.

### 3.4 Format gate

Before MATH-500 is downloaded, every epoch generates condition C on all 100 dev questions and records:

- `natural_delimiter_fraction`: the share of outputs where the model emitted the learned `\n<|im_start|>answer\n` itself
- `extractable_fraction`: the share with an extractable final answer
- `safety_ceiling_fraction`: the share that hit the absolute token ceiling

**Only epoch 5 is gated.** If it emits **zero** natural delimiters, the run stops before any test question is seen and keeps all training artifacts. An explicit, logged override (`format_gate_override.json`) can force evaluation, and such results must be reported as *gate-overridden*.

> In the reported run the override was **pre-set** so the unattended run could not stop at the gate, but it was **never applied**. Epoch 5 emitted natural delimiters on 9 % of dev questions, so the gate passed by itself. The override is not attached to `metrics/dev-format-5.json` or `stages/dev-5.json`. **Results are not gate-overridden.**

### 3.5 Grading and statistics

- **Extraction:** the last explicit `Answer:` / `Final answer:` line, or else the last balanced `\boxed{…}`. The extractor never guesses a trailing number.
- **Equivalence:** an exact literal match first, then `math-verify` 0.9.0 symbolic/numeric comparison (strict, `no_fallback`, 5 s parse/verify timeouts, float rounding 6). `eval()` is never used.
- **Denominator is always 500.** Extraction failures and timeouts count as wrong. Infrastructure failures or unresolved gold/grader errors **halt** the run; they never shrink the denominator.
- **Paired bootstrap:** 10,000 resamples of question IDs with replacement, seed 42, percentile 95 % CI. Intervals are descriptive and **not adjusted for multiple comparisons**.
- **Transitions:** for each comparison, *rescued* means wrong → right and *spoiled* means right → wrong.
- **Repetition-loop heuristic:** three or more adjacent repeats of an 8/16/32/64-token block.

---

## 4. Pipeline

The notebook launches a **detached, resumable driver**. Each GPU stage runs in its own process, so CUDA memory is fully released between training and vLLM.

```mermaid
flowchart TD
    A[Notebook: unpack checksummed payload<br/>+ run identity hash] --> B[Preflight<br/>OS, Python 3.12, gcc, driver ≥570,<br/>VRAM, disk ≥60 GB, RAM, internet]
    B --> C[Pinned venv install<br/>requirements-run2-linux.lock]
    C --> D[Prepare data<br/>download pinned model + s1K, verify SHA-256,<br/>896/100 split, exact token counts]
    D --> E[Fit probe<br/>longest example fwd/bwd/optimizer step]
    E --> F[vLLM capacity probe on base model<br/>MAX_NUM_SEQS 64 → 32 → 16]
    F --> G{{For epoch 1..5}}
    G --> G1[Train 56 updates<br/>+ dev NLL on 555,371 targets]
    G1 --> G2[Merge LoRA in FP32 → BF16 export<br/>FP32 merge check + BF16 agreement check]
    G2 --> G3[Dev generation: C on 100 dev Qs<br/>format metrics]
    G3 --> G
    G --> H{Epoch-5 format gate<br/>natural delimiter > 0?}
    H -- no --> X[Stop: MATH-500 stays sealed<br/>training kept, ZIP packaged]
    H -- yes / override --> I[Download MATH-500<br/>verify question hashes]
    I --> J[Base model: A, B, B2_C, B2_D1024]
    I --> K[Adapted epoch 5: C → D256..D2048, E1, E2]
    J --> L[Grade with frozen extractor + math-verify]
    K --> L
    L --> M[Paired bootstrap, tables, figures,<br/>time / cost / GPU energy]
    M --> N[results.zip + results.zip.sha256]
```

**Resilience:** stages are *sealed* with SHA-256 manifests, and generation journals are append-only JSONL with torn-write repair. Running *Run All* again after a crash or reboot resumes from the last complete stage, epoch or question ID. A later vLLM OOM archives the whole evaluation namespace and replays all inference at a smaller batch size, so batch policies are never mixed within one set of results.

---

## 5. Results

> **Status:** `complete` · **Format gate:** passed naturally (9 % natural delimiters at epoch 5; preset override not applied) · **`results.zip` SHA-256:** `7a3ca84b64fbf4b89ab36545d27c1d22597897d7121f160d66ef552278846bab`

The CSV/JSON sources for every table below are in [`results/tables/`](results/tables/).

### 5.1 Run environment

| Item | Value |
|---|---|
| GPU / VRAM | NVIDIA RTX A2000 12 GB (11.6 GiB usable, 70 W board limit) |
| NVIDIA driver / CUDA | 595.84 / CUDA 12.8 (pinned wheels) |
| OS (native Ubuntu / WSL2) | Native Linux: Pop!_OS 22.04 LTS (Ubuntu 22.04 base), kernel 7.1.1, x86_64 |
| System RAM | 31 GB (14 cores / 28 threads) |
| Training mode selected | `lora` (requested `lora`; fit probe passed) |
| vLLM `MAX_NUM_SEQS` selected | 64 (first probe passed) |
| Seed | 42 |
| OOM-replay evaluations archived | None |
| Merge check (max abs Δ logit, mean argmax agreement) | FP32 merge: max \|Δ\| ≤ 0.0025 in all epochs (tolerance 0.05). BF16 export vs FP32 reference: 0.958 / 0.979 / 0.958 / 0.938 / **0.896** (epochs 1–5). Epoch 5 was exported by hand under a near-tie rule, see [§11](#11-limitations-and-deviations) |

### 5.2 Main results: MATH-500 (n = 500, greedy)

| Condition | Model | Accuracy (%) | Correct / 500 | Mean gen. tokens | Median think tokens | Mean latency (s) | Extraction failures | Wait triggered | Repetition loops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (direct) | Base | 30.4 | 152 | 371 | n/a | 12.3 | 9 | n/a | 0.8 % |
| **B (CoT prompt)** | **Base** | **56.6** | **283** | 808 | n/a | 22.7 | 14 | n/a | 0.6 % |
| B2_C (s1 format) | Base | 41.8 | 209 | 923 | 477 | 29.3 | 112 | n/a | 0.8 % |
| B2_D1024 | Base | 42.4 | 212 | 585 | 477 | 26.8 | 116 | n/a | 0.8 % |
| **C (natural)** | **Adapted** | **41.2** | **206** | 6,787 | 8,192 | 468.9 | 131 | n/a | 3.4 % |
| D256 | Adapted | 34.2 | 171 | 1,314 | 256 | 67.9 | 254 | n/a | 1.0 % |
| D512 | Adapted | 38.8 | 194 | 1,475 | 512 | 85.5 | 216 | n/a | 1.2 % |
| D1024 | Adapted | 41.0 | 205 | 1,884 | 1,024 | 119.7 | 172 | n/a | 1.4 % |
| D2048 | Adapted | 41.8 | 209 | 2,715 | 2,048 | 183.1 | 149 | n/a | 2.0 % |
| E1 (1× Wait) | Adapted | 41.4 | 207 | 7,228 | 8,192 | 554.4 | 126 | 37.0 % | 3.4 % |
| E2 (2× Wait) | Adapted | 40.6 | 203 | 7,482 | 8,192 | 584.5 | 132 | 37.0 % | 3.4 % |

*Mean generated tokens are **logical**: D/E include the reused C prefix. Extraction failures count as incorrect.* Under C, 315 of 500 outputs hit the 8,192-token reasoning cap, 120 hit the answer cap, and 11 timed out (E1: 3, E2: 5). No other condition timed out.

### 5.3 Paired comparisons (Δ = condition − reference, 10,000-resample bootstrap)

| Reference → Condition | Question | Δ accuracy (pp) | 95 % CI (pp) | Rescued (✗→✓) | Spoiled (✓→✗) |
|---|---|---:|---|---:|---:|
| C → A | Adapted thinking vs base direct answer | **−10.8** | [−15.8, −5.6] | 57 | 111 |
| C → B | Adapted thinking vs base CoT | **+15.4** | [+10.8, +20.0] | 109 | 32 |
| C → D256 | Truncate at 256 | **−7.0** | [−10.8, −3.2] | 31 | 66 |
| C → D512 | Truncate at 512 | −2.4 | [−5.6, +0.8] | 28 | 40 |
| C → D1024 | Truncate at 1,024 | −0.2 | [−3.0, +2.6] | 27 | 28 |
| C → D2048 | Truncate at 2,048 | +0.6 | [−2.0, +3.2] | 25 | 22 |
| C → E1 | Extend with 1× Wait | +0.2 | [−1.6, +1.8] | 10 | 9 |
| C → E2 | Extend with 2× Wait | −0.6 | [−2.4, +1.2] | 9 | 12 |
| B2_C → C | **Effect of training** (same format, natural stop) | −0.6 | [−5.6, +4.4] | 81 | 84 |
| B2_D1024 → D1024 | **Effect of training** (same format, 1,024 cap) | −1.4 | [−6.4, +3.4] | 73 | 80 |

*Intervals are descriptive and unadjusted for multiple comparisons. Note the sign: a negative Δ for C → A means A is worse than C.* **Bold** Δ values have a CI that excludes 0.

### 5.4 Training dynamics (per epoch)

| Epoch | Updates | Train loss | Dev NLL (555,371 tokens) | Natural delimiter (dev) | Extractable (dev) | Safety ceiling hit (dev) | Train time (h) | Train tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56 | 0.436 | 0.415 | 3 % | 32 % | 94 % | 2.23 | 631 |
| 2 | 112 | 0.385 | **0.406** | 14 % | 40 % | 85 % | 2.21 | 636 |
| 3 | 168 | 0.355 | 0.407 | 16 % | 39 % | 82 % | 2.21 | 638 |
| 4 | 224 | 0.333 | 0.411 | 11 % | 31 % | 88 % | 2.21 | 638 |
| **5 (primary)** | 280 | 0.323 | 0.415 | 9 % | 35 % | 90 % | 2.21 | 637 |

Dev NLL is lowest at epoch 2 and rises afterwards (mild overfitting). Epoch 5 stays the primary model, as pre-registered. `EVAL_ALL_EPOCHS` was `False`, so there is no per-epoch MATH-500 curve.

### 5.5 Compute, time and energy

| Metric | Value |
|---|---|
| Pipeline wall-clock (observed sessions) | 17.3 h |
| GPU-stage wall-clock | 15.8 h |
| Optimizer updates completed | 280 / 280 |
| Training throughput | 636 input tok/s |
| Inference throughput (incremental) | 770 tok/s over 11,970,727 generated tokens |
| GPU board energy (nvidia-smi, trapezoidal) | 1.09 kWh |
| Estimated cost | n/a (`HOURLY_PRICE=None`) |

*Energy covers the GPU board only, not the whole system.* Stage breakdown: setup and data about 1.5 h, training 11.1 h, per-epoch dev NLL and dev generation 1.9 h, MATH-500 base 0.3 h, adapted 2.4 h, grading and analysis 0.1 h.

### 5.6 Figures

![Accuracy and logical token cost per condition](results/figures/figure1-accuracy-cost.png)
*Figure 1. MATH-500 accuracy (left) and mean logical generated tokens (right) for the 9 core conditions.*

![Paired differences vs C with 95% CIs, and rescued/spoiled counts](results/figures/figure2-paired-transitions.png)
*Figure 2. Paired accuracy difference vs C (left) and wrong→right / right→wrong transitions (right).*

![Train loss, dev NLL and dev format metrics per epoch](results/figures/per-epoch.png)
*Figure 3. Token-mean NLL (train and dev) and dev format fractions across epochs.*

![Accuracy against reasoning budget](results/figures/budget-forcing-curve.png)
*Figure 4. Accuracy against reasoning budget. The adapted model is flat from 1,024 tokens up and never reaches the base CoT prompt (dotted line).*

![Accuracy by MATH-500 subject](results/figures/accuracy-by-subject.png)
*Figure 5. Accuracy by subject for B, B2_C and C.*

### 5.7 Key findings

- **RQ1, SFT vs prompting:** the adapted model (C, 41.2 %) beats direct answering (A, 30.4 %; C → A −10.8 pp [−15.8, −5.6]). It is clearly **worse than plain chain-of-thought** on the base model (B, 56.6 %; C → B +15.4 pp [+10.8, +20.0]).
- **RQ2, effect of training at a fixed format:** **no measurable training effect.** B2_C → C −0.6 pp [−5.6, +4.4] (81 rescued vs 84 spoiled), and B2_D1024 → D1024 −1.4 pp [−6.4, +3.4]. Training shifted *which* questions are solved (better in algebra, prealgebra, geometry and counting; worse in intermediate algebra and number theory), not *how many*.
- **RQ3, truncation curve:** accuracy saturates at **1,024 thinking tokens**. D256 34.2 % (−7.0 pp), D512 38.8 %, D1024 41.0 %, D2048 41.8 %, C 41.2 %. D1024 matches C while using **72 % fewer** logical tokens (1,884 vs 6,787) and about 4× lower latency.
- **RQ4, Wait extension:** no effect. E1 +0.2 pp [−1.6, +1.8] (10 rescued / 9 spoiled), E2 −0.6 pp [−2.4, +1.2] (9 / 12). `Wait` fired on only 37 % of questions, because most traces end at the cap rather than at a natural stop. It added ~440–700 tokens on average.
- **RQ5, training dynamics:** train loss falls steadily (0.436 → 0.323), but dev NLL is lowest at epoch 2 (0.406) and creeps back to 0.415. Natural answer delimiters first appear at epoch 1 (3 %), peak at epoch 3 (16 %), and are 9 % at epoch 5.
- **Failure modes:** non-termination dominates. **315 / 500 C outputs (63 %) hit the 8,192-token thinking cap.** They are correct only 27.3 % of the time, against 64.9 % for the 185 that stop naturally, and 126 of them give no extractable answer. Repetition loops are rare (3.4 %), and there were 11 timeouts.

---

## 6. Discussion

**Budget forcing does not transfer as test-time *scaling* at 1.5B with LoRA, though it works as a cost control.** In s1, the 32B model's accuracy climbs as thinking is extended with `Wait`. Here the accuracy-vs-budget curve is flat from 1,024 tokens upward, and extension does nothing. Extra thinking tokens buy no accuracy at this scale: the model mostly spends them re-deriving or re-checking without converging.

**Training taught the format, not the skill.** The matched controls (B2_C → C, B2_D1024 → D1024) show no net gain. The adapted model learned to produce long s1-style traces (median 8,192 thinking tokens vs 477 for the base model in the same format), but it rarely learned to *end* them: natural delimiters appear on only 9 % of dev questions. When it does finish, it is accurate (64.9 %), but those are likely the easier problems.

**Plain chain-of-thought is the best option for this model.** The base model with a step-by-step prompt reaches 56.6 % at a median of only 485 tokens. That is 15.4 pp above the adapted model, at about 1/8 of the logical token cost.

**Likely reasons and next steps.** The s1K traces come from a much stronger teacher and are long. A 1.5B student imitates their length and self-verification habits without the capacity to converge. Promising follow-ups:

- train on shorter or budget-filtered traces;
- add an explicit termination or length objective (e.g. RL on correctness + length);
- evaluate the epoch-2 checkpoint (best dev NLL) in a separately pre-registered run;
- repeat with full fine-tuning or a 7B base to find where the s1 effect appears.

Points to consider when interpreting the results:

- **B vs C is not a pure training effect.** The prompt and format differ too, so use the matched controls (B2_C → C, B2_D1024 → D1024) to isolate adaptation.
- **This is not an isolated comparison with run 1.** Precision, optimizer, epochs, adapter capacity and the answer readout (no injected label) all changed deliberately.
- `format_gate_override.json` exists in this run but was **not applied** (§3.4), so the results are **not** gate-overridden.

---

## 7. Reproducing the run

### 7.1 Requirements

- **Linux x86_64**: native Ubuntu or **WSL2 Ubuntu** (vLLM does not run on native Windows)
- One NVIDIA GPU with BF16 support (Ampere or newer) and **≥ 12 GB VRAM**
- NVIDIA driver **≥ 570** (the pins use CUDA 12.8). On WSL2, update the *Windows* driver only
- **≥ 60 GB** free disk (LoRA uses ~40 GB; full fine-tuning with five checkpoints needs ~115–120 GB), **≥ 16 GB** RAM, internet access
- No Hugging Face login, token or repository clone is needed

### 7.2 One-time setup

```bash
sudo apt update && sudo apt install -y build-essential curl
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 --seed ~/s1-kernel
~/s1-kernel/bin/pip install jupyterlab
~/s1-kernel/bin/jupyter lab --notebook-dir ~
```

On WSL2, copy the notebook into the Linux home folder (for example `\\wsl$\Ubuntu\home\<you>`), not `/mnt/c`.

### 7.3 Run

1. Open `run2_s1_training_evaluation.ipynb` with the Python 3.12 kernel.
2. Leave the first cell's defaults as they are (full 5-epoch, 500-question run with LoRA) and choose **Run → Run All Cells**.
3. Keep the machine **awake** (disable sleep and Windows Update restarts). Closing the browser tab is fine. Re-open the notebook and *Run All* to reconnect; finished work is never repeated.
4. When the last cell prints `RUN COMPLETE`, collect `results.zip` and `results.zip.sha256` from `~/s1-run2/s1-run2-seed42-full-fp32merge/`.

Headless alternative (what the reported run used):

```bash
~/s1-kernel/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 run2_s1_training_evaluation.ipynb
```

### 7.4 Parameters (first code cell)

| Parameter | Default | Meaning |
|---|---|---|
| `SEED` | `42` | Training/model RNG (the data split stays frozen at 42) |
| `PILOT` | `False` | `True` runs a ~1 h smoke test (3 updates, 20 questions). It usually stops at the format gate, by design |
| `TRAIN_MODE` | `'lora'` | `'auto'` probes full fine-tuning first, then LoRA. Use `'full'` only on a GPU with ≥ 40 GB |
| `MAX_NUM_SEQS` | `64` | vLLM concurrency; the run falls back to 32 or 16 on OOM |
| `GPU_MEMORY_UTILIZATION` | `0.85` | vLLM's VRAM share. Use `0.80` if a display shares the GPU |
| `EVAL_ALL_EPOCHS` | `False` | `True` adds a descriptive D1024 MATH curve for epochs 1–4 (~+4 h) |
| `HOURLY_PRICE` | `None` | Optional cost per hour for the cost table |
| `RUN_NAME` | `'s1-run2-seed42-full-fp32merge'` | Set because the merge-check code changed. Change it again if you change any setting or code |
| `OVERRIDE_REASON` (cell 7) | preset string | Pre-set format-gate override; applied only if epoch 5 emits zero natural delimiters |
| `S1_WORKSPACE` (env) | `~/s1-run2` | Run directory root |

### 7.5 Time (RTX A2000 12 GB)

| Stage | Estimate | **Measured** |
|---|---|---|
| Environment, downloads, probes | ~0.5 h | **1.5 h** (pip install took 83 min) |
| Training: 280 updates over 25.3 M tokens | ~8.5 h (6.5–11 h) | **11.1 h** (~142 s/update) |
| Per-epoch dev NLL, merge/export, dev generation (×5) | ~1.5–2 h | **1.9 h** |
| MATH-500: 11 conditions × 500 | ~3.5 h (2.5–6 h) | **2.7 h** |
| Grading, bootstrap, ZIP | ~0.3 h | **0.1 h** (+ ZIP) |
| **Total** | ≈ 15 h (plan for 11–20 h) | **17.3 h** |

---

## 8. Outputs (`results.zip`)

```
results.zip
├── status.json                  # final state: complete / failed (+ error)
├── archive-manifest.json        # file list, exclusions, resume scope
├── config.json                  # run identity hash + parameters
├── payload_manifest.json        # SHA-256 of every embedded source file
├── training_mode.json           # selected LoRA/full + probe attempts
├── engine_policy.json           # selected vLLM batch size + probe attempts
├── format_gate_override.json    # present (preset) but not applied in this run
├── configs/ manifests/ scripts/ src/   # exact code and frozen manifests used
├── evidence/                    # preflight, pip freeze, nvidia-smi, data audit,
│                                # fit probes, merge checks, grader manifest
├── checkpoints/epoch-{1..5}/    # LoRA adapters + optimizer/scheduler/RNG state
├── metrics/                     # epoch-N.json (loss/NLL/throughput), dev-format-N.json
├── outputs/                     # raw generation journals (JSONL): dev-N, base, adapted
├── grades/                      # graded journals: base.jsonl, adapted.jsonl
├── analysis/
│   ├── table1.csv               # per-condition summary
│   ├── table2.csv               # paired comparisons
│   ├── statistics.json          # full summaries + bootstrap details
│   ├── per-epoch.csv / .png
│   ├── figure1-accuracy-cost.png
│   ├── figure2-paired-transitions.png
│   └── time-cost-energy.json
├── data/math500.json            # the 500 questions + gold answers used
└── logs/                        # driver, per-stage, per-update training logs, GPU telemetry
```

Dense BF16 exports, the base model and full-model optimizer states stay on the workstation disk and are not included in the ZIP. `results.zip.sha256` is a sidecar file, because an archive cannot contain its own hash. The reported archive is 4.7 GB; it is not committed to this repository.

---

## 9. Rigor and integrity safeguards

| Safeguard | How it works |
|---|---|
| **Pinned everything** | Model, tokenizer and datasets pinned by commit hash; a fully resolved dependency lock for Python 3.12 / x86_64 |
| **Byte-level provenance** | s1K parquet, tokenizer files and every source row are SHA-256-checked against run 1; exact token counts (5,066,380 / 4,926,536 / 555,371) are asserted |
| **No test leakage** | 4 contaminated s1K rows are removed. MATH-500 is **not downloaded until the epoch-5 dev gate passes**, and its question hashes must match a frozen manifest |
| **No test-based selection** | The primary epoch is fixed at 5 in advance. The memory probe chooses only the training *method*, never anything based on scores |
| **Paired design** | D/E reuse C's exact saved tokens (prefix equality is asserted), so differences are attributable to the intervention |
| **Fixed denominators** | All 500 questions count; failures are scored as wrong and infrastructure errors halt the run |
| **Run identity** | A hash of parameters + payload guards every stage, checkpoint and journal row, so changed code can never be silently resumed |
| **Durability** | Atomic writes with `fsync`, append-only JSONL with torn-tail repair, checksummed epoch checkpoints |
| **No mixed batch policies** | An OOM during generation archives all scored outputs and replays them at a lower concurrency |
| **Honest cost reporting** | Measured GPU board energy and wall time; no assumed prices and no fabricated zeros |
| **Documented deviations** | Every departure from the pipeline (merge-check fix, manual epoch-5 export) is recorded in `evidence/merge-*.json` and in §11 |

---

## 10. Differences from the s1 paper

| Setting | Released s1 | This run |
|---|---|---|
| Base model | Qwen2.5-**32B**-Instruct | Qwen2.5-**1.5B**-Instruct |
| Data | 1,000 s1K | 896 train / 100 dev / 4 excluded (contamination) |
| Epochs / effective batch | 5 / 16 | 5 / 16 (micro-batch 1 × accumulation 16) |
| Updates | Depends on the distributed loader | Exactly 56 per epoch, 280 total |
| Fine-tuning | Full | **LoRA r64** (full mode available if VRAM allows) |
| Learning rate | 1e-5 | 1e-4 (LoRA) / 1e-5 (full) |
| Optimizer | AdamW (0.9, 0.95), wd 1e-4 | Same, ε = 1e-8 |
| Schedule | 5 % warm-up, cosine to 0 | 14-update warm-up, cosine to 0 at update 280 |
| Precision | BF16 mixed | BF16 autocast, FP32 trainable/optimizer state |
| Context | 32,768 | 9,216 (no example truncated) |
| Backend | FSDP, multi-GPU | Single GPU, PyTorch SDPA + checkpointing; vLLM for inference only |

Verified against the paper's training details and the pinned launcher [`simplescaling/s1@77272c6`](https://github.com/simplescaling/s1/blob/77272c6e925d610257a50b520bad15330b513389/train/sft.sh). This is **not** a claim to replicate the 32B results exactly.

---

## 11. Limitations and deviations

- **Scale:** 1.5B parameters with LoRA has far less capacity than the 32B full fine-tune in the paper, so conclusions may not transfer in either direction.
- **Single seed, greedy decoding:** one training seed (42). Concurrent greedy CUDA generation is not bitwise deterministic.
- **Multiple comparisons:** ten paired comparisons with unadjusted CIs, intended as descriptive evidence.
- **Logical vs wall-clock latency:** latencies come from a shared batched scheduler and are not isolated request speeds.
- **Energy:** GPU board power only; whole-system energy is not measured.
- **Validation scope:** the repository-side tests cover the logic on CPU (schedules, token counts, budgets, extraction, bootstrap, resume). CUDA execution, memory fit, merge tolerance and model quality are verified only by this GPU run itself.

**Deviations during the reported run:**

1. **Merge-check correction (code change, fresh run).** The first full run (`s1-run2-seed42-full`) halted after epoch 1 at the merge check. It compared two BF16 computations (unmerged under autocast vs merged) with atol 0.25. A diagnostic against an exact FP32 reference showed that the merge was correct (max |Δ| 0.001) and that the adapter was intact. BF16 arithmetic alone moves logits by ~5 in this 28-layer model, so the check could never pass. The embedded `scripts/run2/train.py` was changed to the two-step check in §3.2. Because the run identity covers the code, training restarted from scratch under `RUN_NAME = 's1-run2-seed42-full-fp32merge'`.
2. **Manual epoch-5 export (approved by the project owner).** At epoch 5 the BF16 top-1 agreement was **0.896**, just below the 0.90 bar. The FP32 merge itself was exact (max |Δ| 0.0017). All 5 of the 48 probe positions that disagreed were **near-ties**: the FP32 top-1/top-2 margin was 0.011–0.057 logits, and BF16 picked the FP32 second choice. The untrained base scores 0.56–0.63 on the same probes. The epoch-5 export was therefore produced outside the pipeline, with the identical FP32-merge → BF16-cast procedure and a per-position rule (every disagreement must be a near-tie < 0.25 logits, with BF16 choosing the FP32 runner-up). The unmodified pipeline then checksum-validated and sealed it on resume. The full record, including every disagreement, is in `evidence/merge-5.json` (`status: passed_manual_near_tie_criterion`).
3. **Format-gate override preset but unused.** See §3.4.

---

## 12. Repository layout

```
.
├── README.md                              # this file
├── NLP_Project_Report.pdf                 # full project report
├── run2_s1_training_evaluation.ipynb      # self-contained notebook (embedded payload, with the merge-check fix)
└── results/
    ├── results.zip.sha256                 # checksum of the full results archive (not committed)
    ├── figures/                           # figure1-accuracy-cost, figure2-paired-transitions, per-epoch,
    │                                      # budget-forcing-curve, accuracy-by-subject
    └── tables/                            # table1.csv, table2.csv, per-epoch.csv, statistics.json, time-cost-energy.json
```

Sections of the notebook:

| Cell | Purpose |
|---|---|
| 0 | Overview, setup and time estimates |
| 1 | Parameters and run directory |
| 2–3 | Unpack and verify the embedded gzip/base64 payload and compute the run identity |
| 4–5 | Local-PC preflight and the paper-comparison table |
| 6–7 | Optional format-gate override |
| 8 | Launch or attach to the detached background driver |
| 9–10 | Live log monitor with ETA, then final tables, figures and ZIP links |

---

## 13. References

- N. Muennighoff, Z. Yang, W. Shi, X. L. Li, L. Fei-Fei, H. Hajishirzi, L. Zettlemoyer, P. Liang, E. Candès, T. Hashimoto. **s1: Simple test-time scaling.** arXiv:2501.19393, 2025.
- Qwen Team. **Qwen2.5 Technical Report.** arXiv:2412.15115, 2024.
- H. Lightman et al. **Let's Verify Step by Step** (source of the MATH-500 subset). arXiv:2305.20050, 2023.
- D. Hendrycks et al. **Measuring Mathematical Problem Solving with the MATH Dataset.** NeurIPS 2021.
- E. J. Hu et al. **LoRA: Low-Rank Adaptation of Large Language Models.** ICLR 2022.
- W. Kwon et al. **Efficient Memory Management for LLM Serving with PagedAttention (vLLM).** SOSP 2023.
- Hugging Face **math-verify**: https://github.com/huggingface/Math-Verify
