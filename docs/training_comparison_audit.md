# Training comparison with original s1

Inspected 2026-11-17. This is a post-hoc recipe/code/log audit; no new training or generation was started. Model size is a known adaptation and is excluded from the table below so the other differences are visible. The frozen experiment, its scores, PDF and original handoff ZIP are unchanged; this is a separate follow-up audit.

The comparison uses [paper v1, Appendix C](https://arxiv.org/html/2501.19393v1#A3), the [pinned released launcher](https://github.com/simplescaling/s1/blob/77272c6e925d610257a50b520bad15330b513389/train/sft.sh), [training code](https://github.com/simplescaling/s1/blob/77272c6e925d610257a50b520bad15330b513389/train/sft.py), and our actual run manifest, training freeze, 56 logged steps and formatter/backend code. The available repository snapshot includes later material and is not represented as the original paper-v1 release commit. The paper is authoritative for its reported recipe.

## Confirmed differences

| Component | Original s1 | Our accepted run | Interpretation |
|---|---|---|---|
| Updated weights | Full-model SFT in released code | Rank-16 LoRA on q/k/v/o attention projections in all 28 layers; 4,358,144 trainable parameters, about 0.282% of base count | A substantial restriction on adaptation. MLP, embedding and other base weights stay frozen. Effect on accuracy is unmeasured separately. |
| Base storage / training arithmetic | BF16 training, no Q4 conversion in released training path | Affine four-bit base, group 64; FP32 activations and adapters | Quantized training differs from original. FP32 activations themselves are not a reduction in precision; Q4 base approximation is the relevant change. |
| Dataset coverage | 1,000 s1K examples | 896 train; 100 development held out; four train/benchmark overlaps excluded | We retained the development adapter instead of a fresh all-eligible-data run. This is a coverage difference, not evidence that overlap exclusions were a mistake. |
| Training exposure | Five epochs; 315 updates | One epoch; 56 updates | Each retained example was seen once rather than five times. Possible insufficient adaptation, not demonstrated underfitting. |
| Learning rate | 1e-5 | 5e-5 | Numerically five times higher, but LoRA and full-model rates are not directly interchangeable. |
| Rate schedule | 5% warmup; cosine decay to zero | Constant rate; no warmup or decay | A separate optimization change from the rate value. It deserves a development-controlled comparison. |
| AdamW settings | Betas (0.9, 0.95); decay 1e-4 | Betas (0.9, 0.999); decay zero | The optimizer name matches, but its behavior is not identical. These are secondary recipe differences. |
| Training context ceiling | 32,768 | 9,216; longest measured complete example 9,109 | Our complete examples fit. No answer targets were cut and no rows were excluded for length; increasing this limit alone would not restore missing training content. |
| Backend | PyTorch / FSDP | MLX / MLX-LM with a verified FP32 activation wrapper | An implementation change, not by itself proof of an error. Loss/mask/gradient equivalence tests support the implemented objective. |

Paper hyperparameters are documented in [Appendix C](https://arxiv.org/html/2501.19393v1#A3); full-model training follows the [released SFT code](https://github.com/simplescaling/s1/blob/77272c6e925d610257a50b520bad15330b513389/train/sft.py). Actual settings are in [the training freeze](../manifests/training_freeze.json) and [the machine-readable audit](training_comparison_audit.json).

## What matched, and what the logs establish

- Original s1K teacher thinking trajectories and `attempt` answers were preserved, with the released think/answer construction and answer-prefix rule. We did not replace teacher answers with the separate `solution` field or switch to s1K-1.1.
- The user/prompt and added padding are masked; reasoning, answer transition, answer and real assistant ending remain supervised. Complete-sequence and token-boundary audits cover all 996 eligible examples. See [the formatting audit](training_format_audit.md) and [formatter](../src/s1small/formatting.py).
- Effective batch size is **16 examples in both recipes**. Our micro-batch 1 with accumulation 16 achieved that without 16 GPUs. All 56 actual windows contain 16 examples.
- All eight run-recorded training source hashes match the current source. All 896 unique training IDs are present exactly once in the update logs.
- Every update has finite gradients for all 224 trainable adapter tensors. Preclip norms range from 0.06756 to 0.13997; **zero updates were clipped**. Thus clipping did not suppress learning in this run. Adapter reload is exact, and held-out teacher-target NLL improves from 0.563623 to 0.479717. These checks do not prove correct autonomous reasoning, but they provide no evidence that training simply failed to execute.

No new native model computation was required for this audit. Evidence comes from the actual saved manifest, summary, step logs and source hashes, rather than planned configuration comments. The historical `notes` field still describes the abandoned two-trial/all-data plan; the executed counters and accepted-run decision determine what actually ran.

## Inference differences must be separated from training differences

The final test changes prompt/readout as well as adapter when comparing B (43.0%) with C (28.6%). We have not evaluated the adapter under exactly B's prompt and answer allowance, nor the base under the same structured policy as C. Consequently, the 14.4-point gap is not an isolated effect of learned weights.

The intended answer boundary was not observed as a model-generated reasoning role stop. In the full test, intercepted reasoning stops are EOS or a budget limit. The implemented Wait policy therefore does not demonstrate the same learned-boundary behavior described by original s1. C reaches its 8,192-token reasoning ceiling on 238/500 outputs. E1/E2 first segments also diverge from C before intervention on 105/107 questions respectively. These are measured limits on the inference comparison; their exact causes are not isolated.

**Clarification:** Adding `Final Answer:` is not by itself a departure from original s1. [Section 3.1](https://arxiv.org/html/2501.19393v1#S3.SS1) also describes adding it when forcing an early answer. Our distinguishing change is making that label a shared readout for every C/D/E condition after development failures, together with EOS-based stop handling and finite ceilings. A supplied label does not prove the model learned the original answer transition.

Final GPU inference uses dense FP16 reconstruction from the same frozen Q4 base plus the converted adapter; it does not recover the original unquantized weights or perform further training. This numerical path differs from training and from the original paper's evaluation setup. Neither the Q4 nor FP16 contribution to answer accuracy was isolated, so quantization is a hypothesis rather than a proven explanation.

## Focus for any follow-up experiment

1. **First isolate prompt/readout effects.** On held-out development questions, compare the frozen base and frozen adapter under the same B-style reasoning prompt, allowance, decoder and backend. Also examine the structured transition using the saved development traces. This requires inference, not retraining, and answers whether the current weights or evaluation policy account for the apparent regression.
2. **Then test training duration and a scheduled rate.** Use a fresh run or a deliberately specified continuation, preserve held-out development data, and assess checkpoints with both target loss and generated-answer/protocol behavior. Do not blindly copy five epochs or promise that more training will improve accuracy. The current runner explicitly supports only one epoch and a constant schedule, so this would require new implementation and validation, not simply changing command flags.
3. **If the behavior remains weak, isolate adapter scope and quantization.** Compare attention-only LoRA with broader attention-plus-MLP adaptation or a higher-precision base in small controlled pilots. Full fine-tuning is a distinct, more expensive option. These are investigation priorities, not already tested upgrades.
4. **Treat beta/weight decay and extra data coverage as later controls.** Keep the valid overlap exclusions and avoid spending first on a larger training context, which already preserves every eligible sequence.

Use development data or a fresh untouched benchmark to choose new settings. MATH-500 has now been observed and must not silently become a tuning set for a replacement headline result. No additional training is authorized or started by this inspection.
