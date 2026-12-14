# Run 2 notebook validation

## Update 2026-12-12: local RTX A2000 PC

The notebook now targets a local Linux PC (native Ubuntu or WSL2 Ubuntu) with an RTX A2000 12 GB, instead of a RunPod `/workspace` volume. **No CUDA job was launched; the GPU stages remain unmeasured.**

| Change | Why |
|---|---|
| The natural-delimiter gate is enforced only at the primary epoch (5). Epochs 1–4 are recorded as diagnostics. | Previously, a zero-delimiter dev check after epoch 1 halted the run permanently, so the 5-epoch run could never finish. The 1-epoch run-1 adapter emitted zero natural delimiters, so this was a realistic failure. |
| Optional `format_gate_override.json` for the primary epoch. | A failed epoch-5 gate can be evaluated later without retraining. The override is recorded in the dev metrics, the stage seal and the ZIP. |
| The vLLM capacity probe runs on the pinned base before training. | Same architecture, shapes and dtype as the merged exports. Engine failures appear in about 30 minutes instead of after epoch 1. |
| Defaults: `PILOT=False`, `TRAIN_MODE='lora'`, `WORKSPACE=~/s1-run2`, new `GPU_MEMORY_UTILIZATION=0.85`. | Full fine-tuning (~25 GB) cannot fit in 12 GB. `/workspace` is not writable on a normal PC. A display on the same GPU can block vLLM's reservation. |
| Preflight checks: C compiler, Python headers, venv creation, driver ≥ 570, VRAM, free VRAM, disk, RAM, WSL path. | These are the usual local-PC failures for the pinned CUDA 12.8 PyTorch/vLLM/Triton stack. They are caught before the 15-minute install. |
| The monitor prints progress and a training ETA every 10 minutes. | Gives a real time estimate within the first hour. |

**Verification:**
- 18 distinct tests pass in total.
  - `.venv-inference`: 18 tests, 17 passed, 1 skipped (math-verify absent).
  - `.venv-eval`: 15 tests, all passed.
  - Both suites include four new tests: early-epoch diagnostic versus primary-epoch gate, the override path, and the probe-before-training order on the base model.
- The parameter, unpack and preflight cells were executed outside the repository, with Linux faked on macOS and a fake `nvidia-smi`. Problems are listed together, `preflight_failed` is recorded and a diagnostic ZIP is written.
- Every vLLM v0.11.2 API and argument the notebook uses was checked against the tagged source. This includes the startup free-memory rule (free ≥ utilization × total, measured after the CUDA context is created).
- With Transformers 4.57.1, unpadded causal training takes the mask-free GQA SDPA path.

**Time estimate (A2000 12 GB, model-based, not measured):** ~15 h total, plan for 11–20 h.
- Setup: 0.5 h.
- Training: 8.5 h (6.5–11 h).
- Per-epoch dev checks and exports: 1.5–2 h.
- MATH-500: 3.5 h (2.5–6 h).
- Grading and analysis: 0.3 h.

**Basis:**
- Training: 3.1×10¹⁷ FLOPs over 5 epochs, from the measured 5,066,380 tokens per epoch and E[L²] = 34.16 M, at roughly 30–35% of the A2000's ~32 dense BF16 TFLOPS.
- Inference: about 10 M generated tokens, scaled from run-1 4090 throughput by memory bandwidth (288 vs 1,008 GB/s) and concurrency (64 vs 8).

Hashes: notebook `34cb096acd0256a7ea6d8224565a5019e22039d3031a621653e7c1f756487e30`, payload `3a11de3f86b84efb4a2578924f83daa6e2b1e791f04b911f3d0af9f33cf86b23`.

## Original validation — 2026-11-18

**16 distinct local tests passed across two existing environments. No CUDA job was launched.** The notebook includes 26 embedded files and needs no project checkout or asset ZIP. Its complete dependency graph resolved for Linux x86_64 / Python 3.12. The notebook schema, every code cell, source/payload correspondence, and isolated unpack/import outside this repository passed.

| Stage | Implemented | Verified locally |
|---|---|---|
| Preflight and data | Pinned assets/packages, immutable run identity, hardware/version evidence | Linux dependency resolution; all 996 original retained examples re-encoded; 896 train / 100 dev / 4 exclusions; exactly 555,371 dev targets; maximum 9,109 tokens |
| Training | Full/LoRA memory pilots, five epochs/280 updates, mixed BF16, checkpoints and per-epoch dev loss | Complete 56-window coverage, schedule endpoints; custom chunked loss **and gradients** match native tiny Qwen; optimizer/scheduler resume is numerically identical; tiny LoRA merge matches logits |
| Generation | Stored C prefixes, D truncation, E continuation, matched base controls, format gate | Exact prefix equality, answer-only D requests, **cumulative** 8,192 reasoning ceiling, stop accounting, no Wait after a cap, EOS rejected as a natural delimiter, BPE-merged newline accepted |
| Durability | Immediate journals, completed-ID resume, lower-concurrency OOM replay | No duplicate requests on resume; torn final writes retained/repaired; committed corruption/duplicates rejected; inference archived/restarted without losing training checkpoints |
| Grading and analysis | Original grader/metrics, 10,000 paired bootstrap draws, Tables 1–2, Figures 1–2, curves, cost/energy | Synthetic 20-question × 11-condition integration (220 records) graded, analyzed, plotted and archived; grader rerun is idempotent |
| Packaging | Driver/notebook finally blocks; ZIP plus checksum sidecar | Injected pipeline failure still yields a valid diagnostic ZIP; dense weights excluded; ZIP SHA-256 verified |

The first CPU suite ran 16 tests: 15 passed and the integration test skipped because math-verify is absent in that environment. The evaluation environment passed 13 tests including that integration test. Shared tests overlap; this is **16 distinct tests**, not 29 independent tests.

CPU model tests used torch 2.9.1, Transformers 5.10.1 and PEFT 0.21.3 already installed locally. The evaluation environment used the required math-verify 0.9.0 and SymPy 1.14.0, but NumPy 2.4.3 rather than the notebook's pinned 2.2.6. These tests validate logic and mathematical equivalence; they do **not** certify the complete pinned CUDA runtime. Version checks and the actual on-GPU pilot remain mandatory.

Not yet measured: 1.5B GPU memory fit, CUDA training/inference execution, real-model BF16 merge tolerance, delimiter learning, accuracy, time, energy or price. The three-update pilot can legitimately fail its delimiter gate; it must then archive diagnostics without opening MATH-500. See `run2_validation.json` for hashes and exact local validation metadata.
