# DEGET

Anonymous code for **Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer**.

This release includes DEGET and the TIGER baseline on Beauty, Sports, and Toys from Amazon Reviews 2014. It contains source code and configuration files.

## Overview

DEGET transfers dense recommendation knowledge into a generative recommender through three stages:

- **DE-stage:** jointly train the semantic projector and history encoder through full-catalog dense matching. Then, the DEGET tokenizer uses the frozen DE projector as the RQ-VAE encoder. (TIGER instead constructs its original SIDs from semantic item representations and trains its generative model from scratch.)
- **GE-stage:** freeze the entire history encoder and the item representations used as its inputs, and train the decoder and shared SID embeddings for SID generation.
- **T-stage:** combine SID embeddings with frozen item representations for history encoding, and jointly adapt the encoder and decoder.

## Repository Overview

| File / Directory | Description |
| --- | --- |
| `config_TIGER.yaml` | TIGER configuration |
| `config_DE.yaml` | DE-stage configuration |
| `DE_stage.sh` | Train the shared DE-stage model if its checkpoint is missing |
| `run_all_TIGER_0-003_share.sh` | Prepare data and original TIGER SIDs, train TIGER, and evaluate one seed |
| `run_all_TIGER_seeds.sh` | Run TIGER with three seeds in sequence |
| `DEGET_stages/` | DEGET configuration, SID construction, GE/T training, and evaluation scripts |
| `pretrain_semantic_encoder.py` | DE-stage training |
| `prepare_sids.py` | Original TIGER SID construction |
| `model.py`, `shared_embedding_model.py` | Recommendation model and shared SID embeddings |
| `train.py`, `trainer.py`, `test.py` | Training and evaluation |
| `data_utils.py`, `dataset.py`, `tokenizer.py` | Data preparation and history/target encoding |
| `requirement.txt` | Pinned dependencies for the DEGET environment |

The project root is `DEGET/`, and its transfer launchers are in `DEGET_stages/`. Stage entrypoints and result directories use **DE-stage**, **GE-stage**, and **T-stage**. Internal configuration keys such as `semantic_encoder_pretrain_*` and `s1emb_item_embedding_file` retain their original names.

## Environment Setup

Use Linux, Bash, Python 3.9, and a CUDA-capable GPU. The shell launchers use `flock`, provided by Linux `util-linux`.

```bash
conda create -n DEGET python=3.9 -y
conda activate DEGET
cd /xxx/DEGET
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirement.txt
pip check
```

The commands use PyTorch 2.8.0 with CUDA 12.8 and require a compatible NVIDIA driver. Package versions in `requirement.txt` match the supplied working environment. Additional dependencies are installed automatically by pip.

Download the complete [Sentence-T5-base model](https://huggingface.co/sentence-transformers/sentence-t5-base), including its Sentence-Transformers configuration and subdirectories. Then set:

```bash
export SENT_EMB_MODEL=/xxx/sentence-t5-base
```

`/xxx/DEGET` means the directory containing this README. `/xxx/sentence-t5-base` means the local text-model directory. Replace `/xxx` with local paths. The environment variable overrides `sent_emb_model` in all configurations. Project-relative paths such as `./ckpt` and `./data/AmazonReviews2014` are portable and do not need replacement.

## Data Preparation

**The experiment commands automatically prepare the data and can be run directly. The commands below are provided for reference and do not need to be run separately.**

The default data directory is `./data/AmazonReviews2014`. The launchers reuse existing processed files. Otherwise, they download and preprocess the official [Amazon Reviews 2014](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) 5-core reviews and metadata.

| `DATASET_NAME` | Original category | Processed files |
| --- | --- | --- |
| `Beauty` | `Beauty` | `Beauty/Beauty.inter.json`, `Beauty/Beauty.item.json` |
| `Sports` | `Sports_and_Outdoors` | `Sports/Sports.inter.json`, `Sports/Sports.item.json` |
| `Toys` | `Toys_and_Games` | `Toys/Toys.inter.json`, `Toys/Toys.item.json` |

To use a different data root:

```bash
export DATA_DIR=/xxx/AmazonReviews2014
```

`DATA_DIR` is the parent of the `Beauty`, `Sports`, and `Toys` directories. To prepare one dataset from manually downloaded files:

```bash
DATASET_NAME=Beauty REVIEWS_FILE=/xxx/reviews_Beauty_5.json.gz META_FILE=/xxx/meta_Beauty.json.gz nohup bash data_DEGET.sh > Beauty_data_prepare.log 2>&1 &
```

The review and metadata overrides apply only to this command. Wait for preprocessing to finish successfully before starting training. Subsequent runs reuse the processed dataset.

### Download Mirrors

For Hugging Face connectivity issues, use the mirror supported by the code:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

The built-in Beauty data fallback also uses this endpoint.

## Quickstart

These commands require no previously trained recommendation checkpoint. Run them from the project root after setting `SENT_EMB_MODEL`.

Data preparation, training, and evaluation commands run in the background with `nohup`, writing logs directly to the project root. No separate log directory is needed. Environment setup commands run in the foreground.

The paper uses seeds `2024`, `2025`, and `2026`, with `2024` as the default in the configurations. Other recommender seeds are supported: replace `2024` in the single-seed training and evaluation commands with another seed, such as `42`.

### TIGER

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash run_all_TIGER_0-003_share.sh 2024 > Beauty_TIGER_seed2024.log 2>&1 &
```

The launcher prepares data, builds or reuses the original TIGER SIDs, trains the generative model, and evaluates the best validation checkpoint on the test set.

### DEGET

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/run_seed.sh 2024 > Beauty_DEGET_seed2024.log 2>&1 &
```

The launcher prepares data, trains the DE-stage model if missing, builds or reuses the DEGET SIDs, exports frozen item representations, trains and evaluates GE, and then trains and evaluates T. The T-stage initialization is the GE checkpoint for the same dataset and seed.

## Three-Seed Experiments

The following launchers reproduce the paper's default seeds `2024`, `2025`, and `2026` sequentially. Select one dataset command at a time when using the same GPU, or change `GPU_ID` to use different GPUs.

### TIGER

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash run_all_TIGER_seeds.sh > Beauty_TIGER_all_seeds.log 2>&1 &
GPU_ID=0 DATASET_NAME=Sports nohup bash run_all_TIGER_seeds.sh > Sports_TIGER_all_seeds.log 2>&1 &
GPU_ID=0 DATASET_NAME=Toys nohup bash run_all_TIGER_seeds.sh > Toys_TIGER_all_seeds.log 2>&1 &
```

### DEGET

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/run_all_seeds.sh > Beauty_DEGET_all_seeds.log 2>&1 &
GPU_ID=0 DATASET_NAME=Sports nohup bash DEGET_stages/run_all_seeds.sh > Sports_DEGET_all_seeds.log 2>&1 &
GPU_ID=0 DATASET_NAME=Toys nohup bash DEGET_stages/run_all_seeds.sh > Toys_DEGET_all_seeds.log 2>&1 &
```

## Individual Stages and Evaluation

Prepare the shared DEGET assets once:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/prepare_assets.sh > Beauty_DEGET_prepare_assets.log 2>&1 &
```

After asset preparation finishes successfully, run GE and T separately with the same dataset and seed. Run the following commands in order, waiting for each to finish successfully before starting the next.

GE-stage training:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/GE_stage_seed.sh 2024 > Beauty_DEGET_GE_seed2024.log 2>&1 &
```

GE-stage evaluation:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/test_GE_seed.sh 2024 > Beauty_DEGET_GE_test_seed2024.log 2>&1 &
```

T-stage training:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/T_stage_seed.sh 2024 > Beauty_DEGET_T_seed2024.log 2>&1 &
```

T-stage evaluation:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/test_T_seed.sh 2024 > Beauty_DEGET_T_test_seed2024.log 2>&1 &
```

Evaluate an existing TIGER checkpoint:

```bash
GPU_ID=0 DATASET_NAME=Beauty nohup bash test3_TIGER_0-003_share.sh 2024 > Beauty_TIGER_test_seed2024.log 2>&1 &
```

The evaluation scripts load `best.pth` from the requested model/dataset/seed directory. Missing checkpoints cause an error; the scripts do not fall back to a different seed or dataset. SID fingerprints are checked when loading generator checkpoints. Keep the SID cache, DE-stage artifacts, and exported item representations alongside the generator checkpoints.

## Configuration

See [STAGE_PARAMETERS.md](STAGE_PARAMETERS.md) for the complete parameter review and `parameters/` for resolved per-stage snapshots.

| Setting | TIGER | DE-stage | GE-stage | T-stage |
| --- | --- | --- | --- | --- |
| Learning rate | 0.003 | 0.003 | 0.003 | 0.0003 |
| Maximum epochs | 200 | 200 | 200 | 200 |
| Patience | 25 | 10 | 10 | 15 |
| Validation delay | 50 | 0 | 10 | 0 |
| Training batch size | 256 | 256 | 256 | 256 |
| Validation/test batch size | 256 | 256 | 256 | 256 |
| Validation metric | NDCG@10 | NDCG@10 | NDCG@10 | NDCG@10 |
| Beam size | 20 | Not applicable | 20 | 20 |

The encoder and decoder each have four layers, with `d_model=128`, `d_ff=1024`, six heads, `d_kv=64`, and dropout `0.1`. The maximum history length is 20. The DE-stage learning rate is controlled by `semantic_encoder_pretrain_lr`; the generic `lr` field does not set DE-stage optimization.

Alternative SID checkpoint selection:

```bash
RQ_CHECKPOINT_SELECTION=best_usage_then_collision GPU_ID=0 DATASET_NAME=Beauty nohup bash DEGET_stages/prepare_assets.sh > Beauty_DEGET_prepare_assets_best_usage_then_collision.log 2>&1 &
```

Validation selects the best checkpoint using NDCG@10. Test evaluation reports Recall and NDCG at 5, 10, and 20 using the complete test set. Generative evaluation retains the supplied custom beam-search implementation with `constraint_mode=none`; this release does not introduce trie-constrained decoding.

## Output Directories

Generator checkpoints are separated by method, seed, dataset, and stage:

```text
ckpt/TIGER/seed2024/Beauty/TIGER/best.pth
ckpt/DEGET/seed2024/Beauty/GE-stage/best.pth
ckpt/DEGET/seed2024/Beauty/T-stage/best.pth
```

For other runs, the launchers substitute the requested seed (for example, `seed42`) and dataset. `log/`, `results/`, and `tensorboard/` use the same method/seed/dataset organization. Evaluation JSON files are written to:

```text
results/TIGER/seed2024/Beauty/test_TIGER/test_results.json
results/DEGET/seed2024/Beauty/test_GE-stage/test_results.json
results/DEGET/seed2024/Beauty/test_T-stage/test_results.json
```

The shared dense foundation, item representations, and tokenizer assets are stored separately:

```text
artifacts/DEGET/seed2024/Beauty/DE-stage/best.pth
artifacts/DEGET/seed2024/Beauty/s1emb_item_vectors.npy
sid_cache_tiger/Beauty/
sid_cache_deget/Beauty/
```

The DE-stage evaluation is saved as `semantic_encoder_pretrain_results.json` beside its checkpoint. Each tokenizer directory contains its SID JSON, an `ACTIVE_SID.json` pointer, and supporting assets.

Re-running a full launcher reuses prepared data, the existing DE checkpoint, and matching tokenizer assets, then retrains the requested generative stages in the same output directories. For evaluation without retraining, use the test commands above. To retain an earlier trained run when experimenting with different settings, use a separate extracted project directory.

## References

The implementation follows the T5 encoder-decoder architecture and data-processing pipeline used in ActionPiece (ICML 2025).

