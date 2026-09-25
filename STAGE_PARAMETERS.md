# Stage Parameters

These values reflect the provided Bash launchers, YAML configuration, and stage normalization in `train.py`, with no environment overrides. The full resolved settings for Beauty, seed 2024 are in `parameters/DE-stage.yaml`, `parameters/GE-stage.yaml`, `parameters/T-stage.yaml`, and `parameters/TIGER.yaml`. These are review snapshots, not alternative launch configurations. Paths containing `<fingerprint>` stand for the SID file resolved by the launcher. Runtime code still uses the original configurations and launchers.

## Training

| Parameter | DE-stage | GE-stage | T-stage | TIGER |
| --- | --- | --- | --- | --- |
| Optimizer | AdamW | AdamW | AdamW | AdamW |
| Learning rate | 0.003 | 0.003 | 0.0003 | 0.003 |
| Maximum epochs | 200 | 200 | 200 | 200 |
| Patience | 10 | 10 | 15 | 25 |
| Validation delay | 0 | 10 | 0 | 50 |
| Evaluation interval | 1 | 1 | 1 | 1 |
| Training batch size | 256 | 256 | 256 | 256 |
| Validation batch size | 256 | 256 | 256 | 256 |
| Test batch size | 256 | 256 | 256 | 256 |
| Weight decay | 0.05 | 0.05 | 0.05 | 0.05 |
| Scheduler | cosine | cosine | cosine | cosine |
| Warmup steps | min(10000, total_steps // 2) | 10000 | 10000 | 10000 |
| Maximum gradient norm | 1.0 | 1.0 | 1.0 | 1.0 |
| Gradient accumulation | one update per batch | 1 | 1 | 1 |
| Validation metric | NDCG@10 | NDCG@10 | NDCG@10 | NDCG@10 |
| Evaluation cutoffs | 5, 10, 20 | 5, 10, 20 | 5, 10, 20 | 5, 10, 20 |
| Beam size | not applicable | 20 | 20 | 20 |
| Recommender seed | 2024, shared within dataset | 2024 / 2025 / 2026 | 2024 / 2025 / 2026 | 2024 / 2025 / 2026 |
| Encoder | trainable | frozen | trainable | trainable |
| Generative decoder | not optimized | trainable | trainable | trainable |
| Dense item representations | learned via projector | frozen | frozen | not used as history inputs |
| Encoder history input | item representations | item representations | LayerNorm(SID + Item Rep) | SID embeddings |
| Initialization | from scratch | DE encoder | matching GE checkpoint | from scratch |

For DE, optimization uses the `semantic_encoder_pretrain_*` fields. Generic generator settings such as `lr` do not control DE training. In GE, `semantic_decoder_pretrain_*` supplies the effective epochs, patience, validation delay, and evaluation interval.

The seed protocol remains unchanged: each dataset has one seed-2024 DE checkpoint and one seed-2024 tokenizer. GE and T use three recommender seeds with those assets held fixed. TIGER likewise uses one seed-2024 tokenizer and three generative-model seeds. Dataset and recommender seed are included in all generator checkpoint and evaluation paths.

## Architecture and Inputs

| Parameter | Value |
| --- | --- |
| Encoder layers | 4 |
| Decoder layers | 4, for GE/T/TIGER |
| d_model | 128 |
| d_ff | 1024 |
| num_heads | 6 |
| d_kv | 64 |
| dropout_rate | 0.1 |
| activation_function / feed_forward_proj | relu / relu |
| Maximum history length | 20 items |
| Shared SID embeddings | encoder, decoder, output prediction head |
| n_user_tokens / user_token_mode | 1 / hash |
| use_task_tokens | true for GE/T; false for TIGER |
| Text encoder | local Sentence-T5-base, set with SENT_EMB_MODEL |
| Text encoding batch size | 512 |
| Metadata fields | title, price, brand, categories |
| PCA dimension / whiten | 128 / true |
| L2 normalization before / after PCA | false / false |
| Semantic projector dimensions | 128 → 2048 → 1024 → 512 → 256 → 128 |
| Semantic projector activation / dropout | GELU / 0.0 |
| Dense matching temperature | 1.0 |
| DuoRec auxiliary loss | disabled |
| Relation multitask loss | disabled |
| Generation backend / constraint_mode | custom / none |
| Evaluation metrics | Recall and NDCG on the complete validation/test sets |

The T5 activation is ReLU; the semantic projector uses GELU. These are different components.

## SID Construction

| Parameter | DEGET | TIGER |
| --- | --- | --- |
| Tokenizer seed | 2024 | 2024 |
| RQ codebooks | 3 | 3 |
| Codebook size | 256 | 256 |
| Collision codebook size | 256 | 256 |
| Complete SID length | 4 | 4 |
| RQ encoder | frozen DE projector | trainable RQ-VAE encoder |
| RQ-VAE hidden sizes | 2048, 1024, 512, 256, 128 | 2048, 1024, 512, 256, 128 |
| RQ-VAE dropout | 0.0 | 0.0 |
| Optimizer | Adagrad | Adagrad |
| Learning rate | 0.001 | 0.001 |
| Maximum epochs | 20000 | 20000 |
| Batch size | 2048 | 2048 |
| Beta | 0.25 | 0.25 |
| EMA decay | 0.99 | 0.99 |
| Evaluation interval | 100 | 100 |
| Log interval | 500 | 500 |
| Low usage threshold | -1 | -1 |
| Default checkpoint selection | best_collision | best_collision |
| Alternate checkpoint selection | best_usage_then_collision | unchanged |
| Collision assignment | pctx_one_based | tiger_zero_based |
| Automatic collision-codebook expansion | false | false |
| SID construction inside model train/test | disabled | disabled |

`best_collision` minimizes `(collision_rate, max_collision_group, collision_groups, reconstruction_mse)` in lexicographic order. `best_usage_then_collision` first maximizes the sum of codebook usage, then applies the same collision criteria.

```bash
RQ_CHECKPOINT_SELECTION=best_usage_then_collision GPU_ID=0 DATASET_NAME=Beauty bash DEGET_stages/run_all_seeds.sh
```

This selects the alternate policy for the entire DEGET run. Use a separate project copy if retaining an earlier experiment with another policy.
