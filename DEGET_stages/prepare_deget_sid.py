from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_utils import prepare_data
from prepare_sids import (
    assign_collision_digit,
    collision_metrics_from_codes,
    rqvae_checkpoint_selection_key,
    rqvae_selection_policy_text,
)
from utils import (
    apply_environment_overrides,
    apply_overrides,
    json_fingerprint,
    load_config,
    safe_torch_load,
    set_seed,
    sha256_file,
)
from rqvae_deget import DEGETRQVAE


def state_sha256(state_dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        value = state_dict[key]
        h.update(key.encode("utf-8"))
        if torch.is_tensor(value):
            arr = value.detach().cpu().contiguous().numpy()
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(tuple(arr.shape)).encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(repr(value).encode("utf-8"))
    return h.hexdigest()


def module_sha256(module: torch.nn.Module) -> str:
    return state_sha256(module.state_dict())


def resolve_saved_path(value, stage1_ckpt: Path) -> Path:
    if value in (None, "", "null", "none"):
        raise RuntimeError("DE-stage checkpoint does not contain pca_embedding_file")
    p = Path(str(value)).expanduser()
    if p.exists():
        return p.resolve()

    local = stage1_ckpt.parent / p.name
    if local.exists():
        return local.resolve()
    raise FileNotFoundError(f"DE-stage PCA file not found: checkpoint={value}; fallback={local}")


def signature_payload(config, stage1_ckpt: Path, stage1_mlp_sha: str, pca_sha: str):
    return {
        "tokenizer": "DEGET",
        "experiment": "frozen_stage1_mlp_as_rqvae_encoder",
        "dataset": str(config["dataset"]),
        "semantic_input": "exact_stage1_PCA128",
        "stage1_checkpoint_sha256": sha256_file(stage1_ckpt),
        "stage1_mlp_sha256": stage1_mlp_sha,
        "stage1_pca_sha256": pca_sha,
        "encoder_policy": "load DE-stage semantic_mlp_state; frozen; no extra encoder MLP",
        "decoder_policy": "trainable exact mirror of DE-stage MLP using GELU",
        "reconstruction_target": "PCA128",
        "rqvae_ema_decay": float(config.get("rqvae_ema_decay", 0.99)),
        "rqvae_batch_size": int(config.get("rqvae_batch_size", 2048)),
        "rqvae_epochs": int(config.get("rqvae_epochs", 20000)),
        "rqvae_lr": float(config.get("rqvae_lr", 0.001)),
        "rqvae_beta": float(config.get("rqvae_beta", 0.25)),
        "rqvae_low_usage_threshold": int(config.get("rqvae_low_usage_threshold", -1)),
        "rq_n_codebooks": int(config.get("rq_n_codebooks", 3)),
        "rq_codebook_size": int(config.get("rq_codebook_size", 256)),
        "collision_codebook_size": int(config.get("collision_codebook_size", 256)),
        "collision_assignment_mode": str(config.get("collision_assignment_mode", "pctx_one_based")),
        "rqvae_checkpoint_selection": str(config.get("rqvae_checkpoint_selection", "best_collision")),
        "rqvae_eval_interval": int(config.get("rqvae_eval_interval", 100)),
        "tokenizer_seed": int(config.get("tokenizer_seed", 2024)),
    }


def signature(config, stage1_ckpt: Path, stage1_mlp_sha: str, pca_sha: str) -> str:
    raw = json.dumps(signature_payload(config, stage1_ckpt, stage1_mlp_sha, pca_sha), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@torch.no_grad()
def evaluate(model, pca_tensor, batch_size: int):
    was_training = model.training
    model.eval()
    codes = []
    recon_sum = 0.0
    seen = 0
    for start in range(0, int(pca_tensor.shape[0]), int(batch_size)):
        batch = pca_tensor[start:start + int(batch_size)]
        reconstructed, _, _ = model(batch)
        recon_sum += float(F.mse_loss(reconstructed, batch, reduction="sum").detach().cpu())
        seen += int(batch.numel())
        codes.append(model.encode(batch).detach().cpu())
    code_tensor = torch.cat(codes, dim=0)
    metrics = collision_metrics_from_codes(code_tensor)
    metrics["reconstruction_mse"] = recon_sum / float(max(seen, 1))
    metrics["usage_sum"] = int(sum(int(x) for x in metrics["codebook_usage"]))
    if was_training:
        model.train()
    return metrics, code_tensor


def write_active_pointer(cache_dir: Path, sid_path: Path, payload: dict):
    pointer = {
        "sid_file": str(sid_path.resolve()),
        "sid_file_relative": os.path.relpath(str(sid_path.resolve()), str(ROOT.resolve())),
        "tokenizer": "DEGET",
        "mapping_fingerprint": payload.get("mapping_fingerprint"),
        "tokenizer_config_fingerprint": payload.get("tokenizer_config_fingerprint"),
        "note": "DEGET: frozen DE-stage MLP is the RQ-VAE encoder; no extra encoder MLP.",
    }
    with (cache_dir / "ACTIVE_SID.json").open("w", encoding="utf-8") as f:
        json.dump(pointer, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", default=str(HERE / "config_DEGET.yaml"))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--stage1_checkpoint", default=None)
    parser.add_argument("--sid_cache_dir", default=None)
    parser.add_argument("--force", action="store_true")
    args, unknown = parser.parse_known_args()

    config = load_config(args.config_file)
    config = apply_overrides(config, unknown)
    if args.dataset:
        config["dataset"] = args.dataset
    if args.stage1_checkpoint:
        config["stage1_mlp_checkpoint"] = args.stage1_checkpoint
    if args.sid_cache_dir:
        config["sid_cache_dir"] = args.sid_cache_dir
    config = apply_environment_overrides(config)
    config = prepare_data(config)

    dataset = str(config["dataset"])
    set_seed(int(config.get("tokenizer_seed", 2024)), bool(config.get("reproducibility", True)))

    stage1_ckpt = Path(str(config.get("stage1_mlp_checkpoint"))).expanduser()
    if not stage1_ckpt.exists():
        raise FileNotFoundError(f"DE-stage checkpoint not found: {stage1_ckpt}")
    stage1 = safe_torch_load(stage1_ckpt, map_location="cpu")
    if "semantic_mlp_state" not in stage1:
        raise KeyError("DE-stage checkpoint has no semantic_mlp_state")
    if str(stage1.get("semantic_mlp_input")) != "sentence_t5_pca":
        raise RuntimeError("DEGET requires the DE-stage PCA-first semantic MLP checkpoint")

    pca_path = resolve_saved_path(stage1.get("pca_embedding_file"), stage1_ckpt)
    pca = np.load(pca_path).astype("float32")
    if pca.ndim != 2 or pca.shape[1] != int(config.get("semantic_pca_dim", 128)):
        raise ValueError(f"Expected DE-stage PCA matrix [N,128], got {pca.shape}")

    item_path = Path(str(config["data_dir"])) / f"{dataset}.item.json"
    if not item_path.exists():
        raise FileNotFoundError(item_path)
    with item_path.open("r", encoding="utf-8") as f:
        item_metadata = json.load(f)
    item_ids = sorted(int(x) for x in item_metadata.keys())
    stage1_item_ids = [int(x) for x in stage1.get("item_ids", [])]
    if stage1_item_ids != item_ids:
        raise RuntimeError("DE-stage item_ids do not exactly match current dataset item order")
    if len(item_ids) != pca.shape[0]:
        raise RuntimeError(f"DE-stage PCA rows={pca.shape[0]} != items={len(item_ids)}")
    saved_item_sha = stage1.get("item_metadata_sha256")
    current_item_sha = sha256_file(item_path)
    if saved_item_sha is not None and str(saved_item_sha) != current_item_sha:
        raise RuntimeError("DE-stage item metadata SHA256 does not match current item file")

    hidden = [int(x) for x in stage1.get("semantic_mlp_hidden_sizes", config.get("semantic_mlp_hidden_sizes", []))]
    expected = [2048, 1024, 512, 256, 128]
    if hidden != expected:
        raise RuntimeError(f"DEGET contract expects DE-stage hidden sizes {expected}, got {hidden}")

    stage1_mlp_sha = state_sha256(stage1["semantic_mlp_state"])
    pca_sha = sha256_file(pca_path)
    fp = signature(config, stage1_ckpt, stage1_mlp_sha, pca_sha)
    prefix = fp[:12]
    cache_dir = Path(str(config["sid_cache_dir"])) / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    sid_path = cache_dir / f"DEGET_pca128_frozen-S1encoder_rqvae_3x256_collision256_{prefix}.sid.json"

    if sid_path.exists() and not args.force:
        with sid_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if str(payload.get("tokenizer_config_fingerprint")) != fp:
            raise RuntimeError("Existing DEGET SID fingerprint mismatch; use --force")
        write_active_pointer(cache_dir, sid_path, payload)
        print(str(sid_path))
        return

    device = torch.device(str(config.get("rqvae_device", "cuda")) if torch.cuda.is_available() else "cpu")
    pca_tensor = torch.tensor(pca, dtype=torch.float32, device=device)
    model = DEGETRQVAE(
        input_dim=int(pca.shape[1]),
        stage1_hidden_sizes=hidden,
        n_codebooks=int(config.get("rq_n_codebooks", 3)),
        codebook_size=int(config.get("rq_codebook_size", 256)),
        low_usage_threshold=int(config.get("rqvae_low_usage_threshold", -1)),
        decay=float(config.get("rqvae_ema_decay", 0.99)),
        kmeans_seed=int(config.get("tokenizer_seed", 2024)),
        decoder_dropout=float(config.get("rqvae_dropout", 0.0)),
    ).to(device)
    model.load_and_freeze_stage1_encoder(stage1["semantic_mlp_state"])

    encoder_hash_initial = module_sha256(model.encoder)
    if encoder_hash_initial != stage1_mlp_sha:
        raise RuntimeError("Loaded RQ encoder hash differs from DE-stage MLP hash")
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError("DEGET encoder must be fully frozen")
    decoder_trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
    if decoder_trainable <= 0:
        raise RuntimeError("DEGET decoder has no trainable parameters")


    np.save(cache_dir / f"semantic_pca_vectors_{prefix}.npy", pca.astype("float32"))
    encoded_batches = []
    model.eval()
    with torch.no_grad():
        bs = int(config.get("rqvae_batch_size", 2048))
        for start in range(0, pca_tensor.shape[0], bs):
            encoded_batches.append(model.stage1_encode(pca_tensor[start:start+bs]).cpu().numpy().astype("float32"))
    stage1_vectors = np.concatenate(encoded_batches, axis=0)
    stage1_vec_path = cache_dir / f"stage1_encoder_vectors_{prefix}.npy"
    np.save(stage1_vec_path, stage1_vectors)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("[DEGET] dataset=%s items=%d", dataset, len(item_ids))
    logging.info("[DEGET] PCA input=%s shape=%s sha256=%s", pca_path, tuple(pca.shape), pca_sha)
    logging.info("[DEGET] RQ encoder=FROZEN DE-stage MLP hash=%s", stage1_mlp_sha)
    logging.info("[DEGET] encoder dims=128->2048->1024->512->256->128 (GELU)")
    logging.info("[DEGET] decoder dims=128->256->512->1024->2048->128 (GELU), trainable=%d", decoder_trainable)
    logging.info("[DEGET] NO extra MLP before RQ-VAE and NO second RQ-VAE encoder")
    logging.info("[DEGET] reconstruction target=PCA128; quantized latent=DE-stage recommendation item embedding")

    model.generate_codebook(pca_tensor, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adagrad(trainable_params, lr=float(config.get("rqvae_lr", 0.001)))
    loader = DataLoader(
        TensorDataset(torch.tensor(pca, dtype=torch.float32)),
        batch_size=int(config.get("rqvae_batch_size", 2048)),
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    beta = float(config.get("rqvae_beta", 0.25))
    epochs = int(config.get("rqvae_epochs", 20000))
    log_interval = max(int(config.get("rqvae_log_interval", 500)), 1)
    eval_interval = max(int(config.get("rqvae_eval_interval", 100)), 1)
    selection = str(config.get("rqvae_checkpoint_selection", "best_collision")).lower()
    if selection in {"best_usage_collision", "usage_then_collision"}:
        selection = "best_usage_then_collision"
    if selection not in {"best_usage_then_collision", "best_collision", "final"}:
        raise ValueError(f"Unsupported checkpoint selection: {selection}")

    best_path = cache_dir / f"deget_rqvae_best_{selection}_{prefix}.pth"
    final_path = cache_dir / f"deget_rqvae_final_{prefix}.pth"
    history_path = cache_dir / f"deget_rqvae_history_{prefix}.json"
    best_key = None
    best_metrics = None
    history = []
    initial_decoder_hash = module_sha256(model.decoder)
    grad_audited = False

    model.train()
    for epoch in tqdm(range(1, epochs + 1), desc=f"DEGET {dataset} RQ-VAE"):
        total = recon_total = quant_total = unused_total = 0.0
        for (batch_cpu,) in loader:
            batch = batch_cpu.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, quant_loss, unused = model(batch)
            reconstruction = F.mse_loss(reconstructed, batch, reduction="mean")
            loss = reconstruction + beta * quant_loss
            loss.backward()
            if not grad_audited:
                decoder_grad = sum(float(p.grad.detach().abs().sum().cpu()) for p in model.decoder.parameters() if p.grad is not None)
                encoder_grad = sum(float(p.grad.detach().abs().sum().cpu()) for p in model.encoder.parameters() if p.grad is not None)
                if decoder_grad <= 0.0:
                    raise RuntimeError("DEGET gradient audit failed: decoder gradient is zero")
                if encoder_grad != 0.0:
                    raise RuntimeError(f"DEGET gradient audit failed: frozen encoder gradient={encoder_grad}")
                logging.info("[DEGET][GRAD-AUDIT] decoder |grad|=%.8e encoder |grad|=%.8e", decoder_grad, encoder_grad)
                grad_audited = True
            optimizer.step()
            total += float(loss.detach().cpu())
            recon_total += float(reconstruction.detach().cpu())
            quant_total += float(quant_loss.detach().cpu())
            unused_total += float(unused)
        denom = max(len(loader), 1)
        if epoch == 1 or epoch == epochs or epoch % log_interval == 0:
            logging.info(
                "[DEGET] epoch=%d/%d loss=%.6f recon=%.6f quant=%.6f unused=%.3f",
                epoch, epochs, total/denom, recon_total/denom, quant_total/denom, unused_total/denom,
            )
        if epoch == 1 or epoch == epochs or epoch % eval_interval == 0:
            metrics, _ = evaluate(model, pca_tensor, int(config.get("rqvae_batch_size", 2048)))
            metrics["epoch"] = epoch
            history.append(metrics)
            key_policy = selection if selection != "final" else "best_collision"
            key = rqvae_checkpoint_selection_key(metrics, key_policy)
            logging.info(
                "[DEGET][collision] epoch=%d usage=%s usage_sum=%d collision=%.8f max_group=%d recon=%.8f",
                epoch, metrics["codebook_usage"], metrics["usage_sum"], metrics["collision_rate"],
                metrics["max_collision_group"], metrics["reconstruction_mse"],
            )
            if best_key is None or key < best_key:
                best_key = key
                best_metrics = dict(metrics)
                torch.save({
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "collision_metrics": best_metrics,
                    "selection_policy": rqvae_selection_policy_text(key_policy),
                    "tokenizer_config_fingerprint": fp,
                    "stage1_mlp_sha256": stage1_mlp_sha,
                    "encoder_frozen": True,
                    "encoder_arch": [128, 2048, 1024, 512, 256, 128],
                    "decoder_arch": [128, 256, 512, 1024, 2048, 128],
                }, best_path)

    final_metrics, _ = evaluate(model, pca_tensor, int(config.get("rqvae_batch_size", 2048)))
    torch.save({
        "model_state": model.state_dict(),
        "epoch": epochs,
        "collision_metrics": final_metrics,
        "tokenizer_config_fingerprint": fp,
        "stage1_mlp_sha256": stage1_mlp_sha,
        "encoder_frozen": True,
    }, final_path)
    with history_path.open("w", encoding="utf-8") as f:
        json.dump({
            "selection_policy": rqvae_selection_policy_text(selection),
            "best_checkpoint": str(best_path),
            "final_checkpoint": str(final_path),
            "best_metrics": best_metrics,
            "final_metrics": final_metrics,
            "history": history,
        }, f, indent=2)

    selected_path = final_path if selection == "final" else best_path
    selected = safe_torch_load(selected_path, map_location=device)
    model.load_state_dict(selected["model_state"], strict=True)
    encoder_hash_final = module_sha256(model.encoder)
    if encoder_hash_final != stage1_mlp_sha:
        raise RuntimeError("FATAL: selected DEGET RQ-VAE encoder changed from DE-stage MLP despite freeze")
    selected_decoder_hash = module_sha256(model.decoder)
    selected_metrics, code_tensor = evaluate(model, pca_tensor, int(config.get("rqvae_batch_size", 2048)))

    semantic_codes = {
        int(item_id): [int(x) for x in code_tensor[row].tolist()]
        for row, item_id in enumerate(item_ids)
    }
    collision_mode = str(config.get("collision_assignment_mode", "pctx_one_based"))
    item2tokens, collision_capacity, max_group = assign_collision_digit(
        semantic_codes,
        initial_capacity=int(config.get("collision_codebook_size", 256)),
        auto_expand=bool(config.get("auto_expand_collision_codebook", False)),
        mode=collision_mode,
    )
    if collision_capacity != 256:
        raise RuntimeError(f"DEGET requires collision capacity 256, got {collision_capacity}")




    semantic_vector_path = cache_dir / f"semantic_vectors_{prefix}.npy"
    np.save(semantic_vector_path, stage1_vectors.astype("float32"))
    payload = {
        "item2tokens": item2tokens,
        "codebook_size": [256, 256, 256, 256],
        "n_codebooks": 4,
        "tokenizer": "DEGET",
        "tokenizer_variant": "frozen_stage1_mlp_as_rqvae_encoder",
        "fit_scope": "all_catalog_items",
        "collaborative_embedding_used": True,
        "collaborative_source": "DE-stage recommendation-trained semantic MLP",
        "semantic_source": "DE-stage recommendation-adapted MLP(PCA128) item representation",
        "stage1_checkpoint": str(stage1_ckpt.resolve()),
        "stage1_checkpoint_sha256": sha256_file(stage1_ckpt),
        "stage1_pca_file": str(pca_path),
        "stage1_pca_sha256": pca_sha,
        "stage1_mlp_sha256": stage1_mlp_sha,
        "rqvae_encoder_sha256_after_training": encoder_hash_final,
        "rqvae_encoder_frozen": True,
        "rqvae_encoder_is_exact_stage1_mlp": True,
        "extra_pre_rqvae_mlp": False,
        "extra_rqvae_encoder": False,
        "encoder_architecture": [128, 2048, 1024, 512, 256, 128],
        "encoder_activation": "GELU",
        "decoder_architecture": [128, 256, 512, 1024, 2048, 128],
        "decoder_activation": "GELU",
        "decoder_trainable": True,
        "decoder_initial_sha256": initial_decoder_hash,
        "decoder_selected_sha256": selected_decoder_hash,
        "reconstruction_target": "PCA128",
        "quantized_latent": "DE-stage learned recommendation-adapted item embedding",
        "semantic_pca_dim": int(pca.shape[1]),
        "semantic_vector_file": semantic_vector_path.name,
        "semantic_vector_semantics": "DE-stage MLP(PCA128) output; used by T-stage S1Emb-LN bridge",
        "stage1_encoder_vector_file": stage1_vec_path.name,
        "stage1_pca_vector_file": f"semantic_pca_vectors_{prefix}.npy",
        "rqvae_checkpoint_selection": selection,
        "rqvae_selected_checkpoint": selected_path.name,
        "rqvae_selected_epoch": int(selected.get("epoch", -1)),
        "rqvae_selected_collision_metrics": selected_metrics,
        "rqvae_selection_policy": rqvae_selection_policy_text(selection),
        "rqvae_parameters": signature_payload(config, stage1_ckpt, stage1_mlp_sha, pca_sha),
        "tokenizer_config_fingerprint": fp,
        "item_metadata_sha256": current_item_sha,
        "collision_assignment_mode": collision_mode,
        "max_collision_group": max_group,
        "mapping_fingerprint": json_fingerprint(item2tokens),
    }
    with sid_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_active_pointer(cache_dir, sid_path, payload)

    audit = {
        "contract": "PCA128 -> frozen exact DE-stage MLP (=RQ encoder) -> RQ -> trainable mirrored decoder -> PCA128",
        "stage1_checkpoint": str(stage1_ckpt.resolve()),
        "stage1_mlp_sha256": stage1_mlp_sha,
        "encoder_hash_initial": encoder_hash_initial,
        "encoder_hash_final": encoder_hash_final,
        "encoder_unchanged": encoder_hash_initial == encoder_hash_final == stage1_mlp_sha,
        "encoder_trainable_parameters": sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
        "decoder_trainable_parameters": decoder_trainable,
        "decoder_changed": initial_decoder_hash != selected_decoder_hash,
        "extra_pre_rqvae_mlp": False,
        "extra_rqvae_encoder": False,
        "sid_file": str(sid_path.resolve()),
    }
    with (cache_dir / f"DEGET_AUDIT_{prefix}.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    logging.info("[DEGET][AUDIT] encoder unchanged=%s hash=%s", audit["encoder_unchanged"], encoder_hash_final)
    logging.info("[DEGET][AUDIT] decoder changed=%s", audit["decoder_changed"])
    logging.info("[DEGET] selected epoch=%s usage=%s collision=%.8f", selected.get("epoch"), selected_metrics["codebook_usage"], selected_metrics["collision_rate"])
    logging.info("[DEGET] saved SID=%s", sid_path)
    print(str(sid_path))


if __name__ == "__main__":
    main()
