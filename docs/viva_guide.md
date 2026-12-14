# Viva guide (for the team, not for the examiners)

Open two things: the PDF `output/pdf/NLP_Project_Final_Report_Run2.pdf` and the notebook `notebooks/viva_demo.ipynb`. The notebook is saved with its outputs, so every section can be shown without running anything. Re-run only §5 (live question), and §6 if asked.

## How to frame the project

This is a research project, not an app. The "live demo" in the rubric means: load our trained model, run it on a new question, change the variable we studied (the thinking budget), and show the effect. Say this in one sentence at the start:

> We asked whether the s1 recipe (fine-tune on 1,000 reasoning traces, then control thinking length at test time) still works when the model is 20 times smaller and trained on a single 12 GB GPU.

## Running order (about 15 minutes)

| Min | What | Where |
|---|---|---|
| 0-2 | Problem and research question; the s1 paper in two sentences | PDF title page, §1-2 |
| 2-5 | Method: s1K, think/answer format, LoRA, budget forcing; Run 1 then Run 2 | PDF §3-4, Figure 1 |
| 5-8 | Results: three numbers (41.2 / 41.8 / 56.6), budget curve, paper comparison | PDF §6, Figures 3-4, Table 2 |
| 8-14 | Notebook: load model (§1), shapes (§2), data and tokens (§3), loss (§4), live question (§5), budgets (§6) | notebook |
| 14-15 | Limitations and what we would do next | PDF §9-10 |

Each of you should present the part you did and be ready to answer questions about all of it. Agree tonight on who says what.

## Where each rubric item is

| Rubric item | Show |
|---|---|
| A. Problem, method, limitations | PDF §1-4, §9 |
| A. Tokenization, embeddings, attention, loss equations | notebook §2-4 (equations are in the markdown cells) |
| A. Model architecture | notebook §2 |
| B. Dataset loading and preprocessing | notebook §3; code `src/s1small/formatting.py` |
| B. Model modules, forward pass, tensor shapes | notebook §2 (hooks print every shape) |
| B. Code structure | notebook §10 (file and function map) |
| B. Training pipeline | PDF §4-5; code `scripts/run2/train.py`, `driver.py` |
| B. Loss and metrics | notebook §4 (`causal_loss`), §8; code `src/s1small/grading.py` |
| B. Modify and debug | notebook §5 settings cell; the merge-check fix (below) |
| C. Execution, unseen input, output | notebook §1, §5 |
| C. Dataset demo | notebook §3 |
| C. Workflow | PDF Figure 1; notebook §10 |
| D. Metrics, paper comparison, figures | notebook §8, PDF §6-7 |
| D. Error analysis | notebook §7, PDF §6.7 |
| D. Reproducibility | PDF §9, Appendix B (pinned commits, hashes) |

## Likely questions and short answers

**What is budget forcing?** A test-time control of thinking length. If the model thinks past the budget, we close the thinking block and make it answer. If it tries to stop early and we want more thinking, we suppress the stop and append "Wait".

**Why LoRA and not full fine-tuning like the paper?** Full fine-tuning of 1.5B parameters needs about 25 GB of GPU memory; the A2000 has 12 GB. LoRA trains 73.9 M parameters (4.8%) and fits in 7.4 GB.

**Where does 73,859,072 come from?** Rank 64 times (input + output size) for each of the 7 linear layers, 2,637,824 per decoder layer, times 28 layers. Notebook §2 prints the calculation.

**Why is k_proj 1536 to 256 and not 1536 to 1536?** Grouped-query attention: 2 key/value heads of size 128 (= 256) are shared by 12 query heads.

**What does label -100 mean?** PyTorch's cross-entropy ignores positions with label -100. We set it on every prompt token, so the loss only trains on the assistant's thinking and answer.

**Why did fine-tuning not improve accuracy?** At fixed format the change is -0.6 points (95% CI -5.6 to +4.4). The model learned the format of long reasoning but not better reasoning. 63% of its outputs never stop thinking before 8,192 tokens. When it does stop on its own it scores 64.9%. A 1.5B model imitating long traces from a much stronger model mostly learns to keep going.

**Then is the result a failure?** No. It is a clear, measured negative result about scale. The format transfers, budget forcing works as a cost control (a 1,024-token cap gives the same accuracy with 72% fewer tokens), and "Wait" adds nothing at this size.

**Why epoch 5 and not epoch 2, which had the lowest dev NLL?** Epoch 5 was fixed in advance to match the paper. Picking an epoch after looking at results would be selection on the evaluation.

**Why greedy decoding?** It is deterministic: the same input always gives the same output, so conditions can be compared question by question.

**What is the paired bootstrap?** Every condition answers the same 500 questions. We resample questions 10,000 times and recompute the accuracy difference each time; the middle 95% is the confidence interval. "Rescued" and "spoiled" count questions that flip from wrong to right and right to wrong.

**How did you prevent test leakage?** 4 s1K questions that overlap MATH-500 were removed, and the MATH-500 file was not downloaded until training had finished and passed its checks.

**What differs from the paper?** 1.5B instead of 32B, LoRA instead of full fine-tuning, 1 A2000 instead of 16 H100s, MATH-500 only, and at a forced stop we insert only the answer delimiter, not the text "Final Answer:".

**What would you try next?** Train on shorter traces (or the s1.1 traces), add a penalty or a stop signal for overly long thinking, try a 7B model, or use reinforcement learning to teach the model when to stop.

**Run 1 vs Run 2?** Run 1: 1 epoch, 4-bit base on a Mac, small adapter. It scored 28.6% against 43.0% for the base model with a reasoning prompt, and never produced the answer delimiter on the test set. Run 2 matched the paper's 5 epochs and optimizer and fixed that, but accuracy still did not improve.

**Tell us about a bug you fixed (debugging).** The first full run stopped after epoch 1 because the merge check failed. The check compared two BF16 computations with a tolerance that BF16 rounding alone exceeds (logits move by about 5 in a 28-layer model). We compared against an exact FP32 reference, showed the merge was correct (max difference 0.001), changed the check to FP32-vs-FP32 plus a BF16 top-1 agreement test, and restarted from scratch.

## Changes the examiner may ask for (notebook §5 settings cell)

| Request | Change | What to predict |
|---|---|---|
| "Give it less thinking" | `THINK_BUDGET = 256` | Answer forced earlier, more often wrong (34.2% vs 41.0% over 500 questions) |
| "Make it think longer" | `WAITS = 1` | Only matters if the model stops by itself; on the benchmark it changed nothing (+0.2 points) |
| "Try your own question" | edit `MY_QUESTION`, `MY_GOLD` | |
| "Use the base model" | run §9 | Same tokenizer and shapes; the base model with a normal prompt is better (56.6%) |

## Backup plan

If the live cell is slow, let it stream; the text appears as it is generated (about 11 tokens per second on the Mac, so 1-2 minutes per question). If anything fails, scroll to the saved outputs, which come from a real run of the same cells.
