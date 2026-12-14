# s1-style test-time scaling on Qwen2.5-1.5B

Research project by **Faisal Imran (2023189)** and **Muhammad Ibrahim (2023447)**. We apply the s1 recipe (Muennighoff et al., 2025) at small scale: we fine-tune Qwen2.5-1.5B-Instruct on the 1,000 s1K reasoning traces, then evaluate it on all 500 MATH-500 questions with budget forcing. There were two runs. **Run 2 is the final result.** Run 1 was an earlier one-epoch attempt on a laptop and is documented further down.

## Final result: Run 2 (5 epochs, one RTX A2000)

Setup:
- **Model:** Qwen2.5-1.5B-Instruct in BF16. LoRA r = 64, α = 128 on all linear layers, which is 73.9 M trainable parameters.
- **Training:** 5 epochs (280 updates) at effective batch 16. AdamW with learning rate 1e-4 and a cosine schedule.
- **Hardware and time:** one RTX A2000 12 GB, 17.3 h for the whole pipeline (11.1 h of training).
- **Evaluation:** vLLM with greedy decoding, graded with math-verify. Every condition answers the same 500 questions, compared with a paired bootstrap.

| Condition | Accuracy | Mean tokens |
|---|---:|---:|
| Base, answer only (A) | 30.4% | 371 |
| **Base, step-by-step prompt (B)** | **56.6%** | 808 |
| Base, s1 think/answer format (B2_C) | 41.8% | 923 |
| Base, s1 format, cap 1,024 (B2_D1024) | 42.4% | 585 |
| **Fine-tuned, natural thinking up to 8,192 (C)** | **41.2%** | 6,787 |
| Fine-tuned, cap 256 / 512 / 1,024 / 2,048 (D) | 34.2% / 38.8% / 41.0% / 41.8% | 1,314 / 1,475 / 1,884 / 2,715 |
| Fine-tuned, 1 or 2 forced "Wait" (E1 / E2) | 41.4% / 40.6% | 7,228 / 7,482 |

- **Fine-tuning taught the format, not better accuracy.** In the same prompt format, the fine-tuned model is −0.6 points from the base model (95% CI −5.6 to +4.4). The base model with a step-by-step prompt is better than both.
- **The main failure is that the model does not stop thinking.** 63% of fine-tuned outputs reach the 8,192-token thinking cap. When the model stops by itself, it scores 64.9%.
- **Budget forcing works as a cost control.** A 1,024-token cap gives the same accuracy as natural thinking with 72% fewer tokens. Extending with "Wait" has no measurable effect at this size.

Files:
- [Final report (PDF)](docs/reports/NLP_Project_Final_Report_Run2.pdf).
- [The notebook that ran on the A2000, with all outputs](notebooks/run2_s1_training_evaluation_A2000.executed.ipynb). The same notebook without outputs is [here](notebooks/run2_s1_training_evaluation_A2000.ipynb).
- [Viva demo notebook](notebooks/viva_demo.ipynb). It loads the trained model from Hugging Face and shows the architecture, preprocessing, loss, budget forcing on new questions, and error analysis.
- Result tables, statistics and provenance: [docs/run2/source](docs/run2/source). Pipeline code: [scripts/run2](scripts/run2).
- Trained model on Hugging Face: [LoRA adapters, epochs 1–5](https://huggingface.co/ibrahim14072003/Qwen2.5-1.5B-Instruct-s1K-LoRA) and the [merged epoch-5 model](https://huggingface.co/ibrahim14072003/Qwen2.5-1.5B-Instruct-s1K-merged).
- Upstream run record: [Mibrahim2003/NLP-Project @ b71dcd3](https://github.com/Mibrahim2003/NLP-Project/tree/b71dcd3253ad5b871e2ff2d29fc271f882411979).

## Run 1 (earlier attempt): 1 epoch on an Apple M1

Run 1 trained on an Apple M1 MacBook Air with 8 GB unified memory. The separately frozen full evaluation ran on one RTX 4090 using FP16/vLLM. The sections below describe Run 1 only.

### Measured result (Run 1)

All **500 MATH-500 questions x nine conditions = 4,500 outputs and resolved grades** are verified. No infrastructure failures or timeouts occurred. All failures remain in the denominator.

| Policy | Accuracy | Mean generated tokens |
|---|---:|---:|
| Base direct A | 18.0% | 344.9 |
| Base reasoning B | 43.0% | 1,413.9 |
| Adapted bounded natural C | 28.6% | 4,178.5 |
| Adapted cap 256 | 20.6% | 283.0 |
| Adapted cap 512 | 27.0% | 448.2 |
| Adapted cap 1024 | 28.6% | 749.1 |
| Adapted cap 2048 | 28.2% | 1,236.5 |
| Adapted up to one Wait | 27.2% | 5,059.5 |
| Adapted up to two Waits | 28.8% | 5,441.0 |

D1024 matches C's observed accuracy with **82.1% fewer output tokens**; this is not proof of statistical equivalence. E2 adds one net correct answer with 30.2% more tokens; its paired difference is +0.2 pp, 95% interval [-2.2, 2.6]. There is no clear continuation benefit in this run. B/C change prompting/readout and adapter together, so their difference is not a pure tuning effect. About one fifth of E1/E2 first reasoning segments differ from C before intervention, further limiting causal interpretation.

### Deliverables (Run 1)

- [Paper, editable Markdown](docs/paper.md); rendered PDF: [docs/reports/Run1_s1-small-model-report.pdf](docs/reports/Run1_s1-small-model-report.pdf).
- [Complete results, uncertainty and figures](docs/results.md), [machine-readable table](docs/final_results.json), and [all 24 qualitative cases](docs/error_cases.md).
- [Reproduction and asset instructions](docs/reproducibility.md), [demo/presentation notes](docs/demo_notes.md), and [publication assessment](docs/publication_readiness.md).
- [Ten-stage plan and execution history](plan.md), [original proposal](NLP_Proposal.pdf), [training-format audit](docs/training_format_audit.md), [first-run review](docs/first_trial_review.md), and [local hardware measurements](docs/hardware.md).
- [RunPod vLLM notebook](notebooks/runpod_inference.ipynb) and [guide](docs/runpod_inference.md). It uses a separate workspace and saves durable results; rerunning is optional.
- Local complete handoff: `output/s1-project-handoff.zip`; checksums/file inventory: [docs/handoff.json](docs/handoff.json). Models, datasets, raw traces and rendered packages stay outside Git.

The accepted adapter learned from **896 complete s1K training examples**, with 100 development examples retained; four training/benchmark overlaps were conservatively excluded. No sequence was truncated or dropped for length. One epoch / 56 updates completed with rank-16 attention LoRA and affine Q4/group-64 base weights, FP32 activations/adapters. Teacher-target development NLL fell 14.9%, which is not answer accuracy. The user chose this run only; the second trial and fresh all-data retraining were skipped.

### Inspect or reproduce Run 1 without a GPU

From this repository root, use the saved local assets and `.venv-eval`:

```bash
.venv-eval/bin/python scripts/audit_runpod_archive.py 'nlp-runpod-vllm-results (1).zip'
MPLCONFIGDIR=tmp/matplotlib .venv-eval/bin/python scripts/finalize_study.py --pdf
.venv-eval/bin/python scripts/demo_results.py
PYTHONPATH=src .venv-eval/bin/python -m unittest discover -s tests -v
```

A source clone alone contains no raw predictions or weights. See the reproduction guide for fresh-environment locks, exact assets, optional GPU conversion/generation, and a bounded live Mac demo. The downloaded result ZIP is verified by SHA-256 and the complete analysis was independently recomputed. Its 4,500 resolved grades are final; the archived pre-grading generation summary retains its historical `test_scored: false` field.

**Local generation is intentionally stopped.** Its 1,287 partial outputs are preserved, ungraded and excluded from these scores. The PAUSE marker remains in place; do not resume the old training/benchmark scheduler. No further heavy training or generation is required for the completed project deliverables.

## Provenance and release status

GPU source commit: `1cae805a2a29b7ba769838380f2fd71f058fa824`. Model and dataset revisions, distinct Mac/GPU freezes, adapter fingerprint, package versions and hardware/runtime accounting are documented in the paper and handoff. Final evaluation reconstructs the frozen Q4 base into FP16 and converts the learned adapter; it does not substitute the original dense base or retrain. The GPU generation window is 2.29 hours, not total rental time; per-output concurrent latency must not be summed as GPU-hours.

Original reference: Muennighoff et al. (2025), [s1: Simple test-time scaling, original version](https://arxiv.org/abs/2501.19393v1), [official implementation](https://github.com/simplescaling/s1). Original s1K is used, not s1K-1.1. Source revisions are pinned in `configs/sources.json`.

Inspected Qwen/s1K metadata declare Apache-2.0; the inspected MATH-500 metadata does not declare a license. No project-wide license grant or venue submission is implied; the Run 2 model on Hugging Face carries its own Apache-2.0 card. Keep the local package private until redistribution terms are reviewed. `CITATION.cff` identifies this project report without inventing a DOI or publication venue.
