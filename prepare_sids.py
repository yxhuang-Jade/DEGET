import argparse
import hashlib
import json
import logging
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data_utils import metadata_to_text, prepare_data
from rqvae import RQVAEModel
from utils import apply_environment_overrides, apply_overrides, json_fingerprint, load_config, safe_torch_load, set_seed, sha256_file




class SemanticProjectionMLP(nn.Module):

    def __init__(self, input_dim, hidden_sizes, dropout=0.0):
        super().__init__()
        sizes = [int(input_dim)] + [int(x) for x in hidden_sizes]
        layers = []
        for idx in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[idx], sizes[idx + 1]))
            if idx < len(sizes) - 2:
                layers.append(nn.GELU())
                if float(dropout) > 0.0:
                    layers.append(nn.Dropout(float(dropout)))
        self.net = nn.Sequential(*layers)
        self.output_dim = sizes[-1]

    def forward(self, x):
        return self.net(x)


def _apply_checkpoint_pca(config, raw_embeddings, checkpoint):

    if checkpoint.get('semantic_mlp_input') != 'sentence_t5_pca':
        raise RuntimeError(
            'semantic_encoder_checkpoint was not produced by the PCA-first SemEnc pipeline. '
            'Please rerun run_pretrain_semantic_encoder.sh with the fixed code.'
        )
    required = ['pca_components', 'pca_mean', 'pca_explained_variance']
    missing = [k for k in required if k not in checkpoint]
    if missing:
        raise RuntimeError('semantic_encoder_checkpoint missing PCA tensors: %s. Rerun Stage 0.' % missing)

    components = checkpoint['pca_components']
    mean = checkpoint['pca_mean']
    explained_variance = checkpoint['pca_explained_variance']
    if torch.is_tensor(components):
        components = components.cpu().numpy()
    if torch.is_tensor(mean):
        mean = mean.cpu().numpy()
    if torch.is_tensor(explained_variance):
        explained_variance = explained_variance.cpu().numpy()
    components = np.asarray(components, dtype='float32')
    mean = np.asarray(mean, dtype='float32')
    explained_variance = np.asarray(explained_variance, dtype='float32')

    x = (raw_embeddings.astype('float32') - mean[None, :]).dot(components.T)
    if bool(checkpoint.get('semantic_pca_whiten', config.get('semantic_pca_whiten', True))):
        x = x / np.sqrt(np.maximum(explained_variance[None, :], 1.0e-12))
    x = x.astype('float32')
    if bool(checkpoint.get('semantic_l2_normalize_after_pca', config.get('semantic_l2_normalize_after_pca', False))):
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.clip(norms, 1.0e-12, None)
    return x.astype('float32')


def _project_sentence_embeddings_with_pretrained_mlp(config, embeddings, cache_dir, signature):
    ckpt_path = config.get('semantic_encoder_checkpoint')
    if ckpt_path in (None, '', 'null', 'none'):
        raise RuntimeError('use_semantic_mlp_for_sid=true but semantic_encoder_checkpoint is not set')
    ckpt_path = Path(str(ckpt_path)).expanduser()
    if not ckpt_path.exists():
        raise FileNotFoundError('semantic_encoder_checkpoint not found; run pretrain_semantic_encoder.py first: %s' % ckpt_path)
    try:
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location='cpu')

    pca_embeddings = _apply_checkpoint_pca(config, embeddings, checkpoint)
    np.save(cache_dir / ('sentence_pca_embeddings_from_semenc_%s.npy' % signature[:12]), pca_embeddings.astype('float32'))

    hidden_sizes = checkpoint.get('semantic_mlp_hidden_sizes') or config.get('semantic_mlp_hidden_sizes')
    mlp = SemanticProjectionMLP(int(pca_embeddings.shape[1]), hidden_sizes, float(config.get('semantic_mlp_dropout', 0.0)))
    mlp.load_state_dict(checkpoint['semantic_mlp_state'], strict=True)
    device = torch.device(str(config.get('rqvae_device', 'cuda')) if torch.cuda.is_available() else 'cpu')
    mlp.to(device).eval()
    batch_size = int(config.get('sent_emb_batch_size', 512))
    projected = []
    with torch.no_grad():
        for start in range(0, pca_embeddings.shape[0], batch_size):
            batch = torch.tensor(pca_embeddings[start:start + batch_size], dtype=torch.float32, device=device)
            projected.append(mlp(batch).detach().cpu().numpy().astype('float32'))
    vectors = np.concatenate(projected, axis=0).astype('float32')
    if vectors.shape[1] != int(config['semantic_pca_dim']):
        raise ValueError('Projected semantic dimension is %d but semantic_pca_dim/d_model is %d' % (vectors.shape[1], int(config['semantic_pca_dim'])))
    np.save(cache_dir / ('semantic_mlp_vectors_%s.npy' % signature[:12]), vectors)
    return vectors

PCTX_REQUIRED = {
    'sent_emb_batch_size': 512,
    'semantic_pca_dim': 128,
    'semantic_pca_whiten': True,
    'rqvae_hidden_sizes': [2048, 1024, 512, 256, 128],
    'rqvae_dropout': 0.0,
    'rqvae_ema_decay': 0.99,
    'rqvae_batch_size': 2048,
    'rqvae_epochs': 20000,
    'rqvae_lr': 0.001,
    'rqvae_beta': 0.25,
    'rqvae_log_interval': 500,
    'rqvae_low_usage_threshold': -1,
    'rq_n_codebooks': 3,
    'rq_codebook_size': 256,
    'collision_codebook_size': 256,
}


def validate_pctx_rqvae_config(config):
    if str(config.get('rq_backend', 'nn_rqvae')).lower() != 'nn_rqvae':
        raise ValueError('This project intentionally uses Pctx neural RQ-VAE, not Faiss RQ.')
    for key, expected in PCTX_REQUIRED.items():
        actual = config.get(key)
        if isinstance(expected, list):
            actual = [int(x) for x in actual]
        elif isinstance(expected, bool):
            actual = bool(actual)
        elif isinstance(expected, int):
            actual = int(actual)
        else:
            actual = float(actual)
        if actual != expected:
            raise ValueError('Pctx RQ-VAE parameter mismatch: %s=%r, expected %r' % (key, actual, expected))
    fields = list(config.get('semantic_metadata_fields', []))
    required_fields = ['title', 'price', 'brand', 'categories']
    if fields != required_fields:
        raise ValueError('semantic_metadata_fields must exactly equal %r, got %r' % (required_fields, fields))
    if bool(config.get('semantic_l2_normalize', False)):
        raise ValueError('Pctx sentence embeddings are not L2-normalized before PCA')
    if bool(config.get('semantic_l2_normalize_after_pca', False)):
        raise ValueError('Pctx semantic PCA output is not L2-normalized')
    if str(config.get('rqvae_optimizer', '')).lower() != 'adagrad':
        raise ValueError('Pctx neural RQ-VAE uses Adagrad')
    if bool(config.get('auto_expand_collision_codebook', False)):
        raise ValueError('Pctx collision codebook is fixed; auto expansion must be false')
    if int(config.get('n_user_tokens', 0)) < 1:
        raise ValueError('n_user_tokens must be positive')
    expected_codebook = [256, 256, 256, 256]
    if [int(x) for x in config.get('codebook_size', [])] != expected_codebook:
        raise ValueError('codebook_size must be [256, 256, 256, 256] for Pctx-style collision digit')
    if int(config.get('n_codebooks', 0)) != 4:
        raise ValueError('n_codebooks must be 4: three semantic digits plus one collision digit')



def _normalise_optional_path(value):
    if value in (None, '', 'null', 'none'):
        return None
    return Path(str(value)).expanduser()


def _resolve_reuse_cache_dataset_dir(config):

    source_root = _normalise_optional_path(config.get('reuse_sid_cache_dir'))
    if source_root is None:
        return None
    dataset = str(config['dataset'])
    if source_root.name == dataset:
        return source_root
    return source_root / dataset


def _pick_reuse_sid_file(config, source_dataset_dir, item_path):
    explicit = _normalise_optional_path(config.get('reuse_sid_file'))
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError('reuse_sid_file does not exist: %s' % explicit)
        return explicit
    if source_dataset_dir is None or not source_dataset_dir.exists():
        raise FileNotFoundError('reuse_sid_cache_dir dataset directory does not exist: %s' % source_dataset_dir)
    candidates = sorted(source_dataset_dir.glob('*.sid.json'))
    if not candidates:
        candidates = sorted(source_dataset_dir.glob('*.json'))
    if not candidates:
        raise FileNotFoundError('No SID json found in reuse cache directory: %s' % source_dataset_dir)

    current_sha = sha256_file(item_path)
    exact = []
    for path in candidates:
        try:
            with open(path, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
            if 'item2tokens' not in payload:
                continue
            if payload.get('item_metadata_sha256') in (None, current_sha):
                exact.append(path)
        except Exception:
            continue
    if exact:

        return max(exact, key=lambda p: p.stat().st_mtime)
    raise ValueError(
        'Found SID json files in %s, but none matches current item metadata sha256=%s. '
        'Set reuse_sid_file explicitly if you really want a specific file.'
        % (source_dataset_dir, current_sha)
    )


def _copy_if_exists(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def copy_reused_sid_cache_if_requested(config, sid_path, cache_dir, item_path):

    source_dataset_dir = _resolve_reuse_cache_dataset_dir(config)
    if source_dataset_dir is None:
        return False

    expected_fingerprint = tokenizer_config_fingerprint(config)
    target_prefix = expected_fingerprint[:12]
    source_sid_path = _pick_reuse_sid_file(config, source_dataset_dir, item_path)
    with open(source_sid_path, 'r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if 'item2tokens' not in payload:
        raise ValueError('Reused SID file has no item2tokens: %s' % source_sid_path)

    current_sha = sha256_file(item_path)
    source_sha = payload.get('item_metadata_sha256')
    if source_sha is not None and str(source_sha) != current_sha:
        raise ValueError(
            'Reused SID file item metadata sha256 mismatch: %s has %s, current item file has %s'
            % (source_sid_path, source_sha, current_sha)
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    source_fingerprint = str(payload.get('tokenizer_config_fingerprint') or '')
    source_prefix = source_fingerprint[:12] if source_fingerprint else source_sid_path.stem.split('_')[-1].replace('.sid', '')[:12]

    semantic_name = payload.get('semantic_vector_file') or payload.get('semantic_vectors_file')
    semantic_src = None
    if semantic_name not in (None, '', 'null', 'none'):
        semantic_src = Path(str(semantic_name))
        if not semantic_src.is_absolute():
            semantic_src = source_sid_path.parent / semantic_src
    if semantic_src is None or not semantic_src.exists():
        semantic_candidates = []
        if source_fingerprint:
            semantic_candidates.append(source_sid_path.parent / ('semantic_vectors_%s.npy' % source_prefix))
        semantic_candidates.extend(sorted(source_sid_path.parent.glob('semantic_vectors_*.npy')))
        semantic_candidates.append(source_sid_path.parent / 'semantic_vectors.npy')
        semantic_src = next((p for p in semantic_candidates if p.exists()), None)
    if semantic_src is None or not semantic_src.exists():
        raise FileNotFoundError(
            'Cannot find semantic_vectors .npy next to reused SID file: %s' % source_sid_path
        )

    semantic_dst = cache_dir / ('semantic_vectors_%s.npy' % target_prefix)
    _copy_if_exists(semantic_src, semantic_dst)

    _copy_if_exists(semantic_src, cache_dir / 'semantic_vectors.npy')



    for stem in ['sentence_embeddings', 'pca_components', 'pca_mean', 'pctx_rqvae']:
        copied = False
        if source_prefix:
            copied = _copy_if_exists(source_sid_path.parent / ('%s_%s.%s' % (stem, source_prefix, 'pth' if stem == 'pctx_rqvae' else 'npy')), cache_dir / ('%s_%s.%s' % (stem, target_prefix, 'pth' if stem == 'pctx_rqvae' else 'npy')))
        if not copied:
            pattern = '%s_*.%s' % (stem, 'pth' if stem == 'pctx_rqvae' else 'npy')
            candidates = sorted(source_sid_path.parent.glob(pattern))
            if candidates:
                _copy_if_exists(max(candidates, key=lambda p: p.stat().st_mtime), cache_dir / ('%s_%s.%s' % (stem, target_prefix, 'pth' if stem == 'pctx_rqvae' else 'npy')))



    payload['semantic_vector_file'] = semantic_dst.name
    payload['semantic_vectors_file'] = semantic_dst.name
    payload['tokenizer_config_fingerprint_original'] = payload.get('tokenizer_config_fingerprint')
    payload['tokenizer_config_fingerprint'] = expected_fingerprint
    payload['item_metadata_sha256'] = current_sha
    payload['reused_sid_cache_from'] = str(source_sid_path)
    payload['reuse_policy'] = 'copied baseline SID item2tokens and semantic vectors; no sentence-t5/PCA/RQ-VAE rerun'

    sid_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sid_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    logging.info('Copied reused SID cache from %s to %s', source_sid_path, sid_path)
    logging.info('Copied reused semantic vectors from %s to %s', semantic_src, semantic_dst)
    return True



def _read_sid_payload(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _active_sid_pointer_path(config):
    dataset = str(config['dataset'])
    return Path(str(config['sid_cache_dir'])) / dataset / 'ACTIVE_SID.json'


def _candidate_existing_path(path_like):
    if path_like in (None, '', 'null', 'none'):
        return None
    p = Path(str(path_like)).expanduser()
    if p.exists():
        return p
    return None


def _candidate_from_pointer_value(value):
    if value in (None, '', 'null', 'none'):
        return None
    p = Path(str(value)).expanduser()
    if p.exists():
        return p



    q = Path.cwd() / str(value)
    if q.exists():
        return q
    return None


def write_active_sid_pointer(config, sid_path):
    sid_path = Path(str(sid_path)).expanduser()
    try:
        payload = _read_sid_payload(sid_path)
    except Exception:
        payload = {}
    pointer_path = _active_sid_pointer_path(config)
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel = os.path.relpath(str(sid_path.resolve()), str(Path.cwd().resolve()))
    except Exception:
        rel = str(sid_path)
    pointer = {
        'sid_file': str(sid_path.resolve()),
        'sid_file_relative': rel,
        'mapping_fingerprint': payload.get('mapping_fingerprint'),
        'tokenizer_config_fingerprint': payload.get('tokenizer_config_fingerprint'),
        'semantic_vector_file': payload.get('semantic_vector_file'),
        'note': 'Downstream train/test must reuse this SID file. They must not rerun sentence-T5/PCA/RQ-VAE.',
    }
    with open(pointer_path, 'w', encoding='utf-8') as handle:
        json.dump(pointer, handle, ensure_ascii=False, indent=2)
    return pointer_path


def find_sid_by_mapping_fingerprint(config, mapping_fingerprint):
    if mapping_fingerprint in (None, '', 'null', 'none'):
        return None
    dataset = str(config['dataset'])
    cache_dir = Path(str(config['sid_cache_dir'])) / dataset
    if not cache_dir.exists():
        return None
    for path in sorted(cache_dir.glob('*.sid.json')):
        try:
            payload = _read_sid_payload(path)
        except Exception:
            continue
        if str(payload.get('mapping_fingerprint')) == str(mapping_fingerprint):
            return path
    return None


def resolve_existing_sid_assets(config, checkpoint=None):

    explicit = _candidate_existing_path(config.get('sid_file'))
    if explicit is not None:
        return str(explicit)

    if isinstance(checkpoint, dict):
        ckpt_sid = _candidate_existing_path(checkpoint.get('sid_file'))
        if ckpt_sid is not None:
            return str(ckpt_sid)

    pointer_path = _active_sid_pointer_path(config)
    if pointer_path.exists():
        try:
            pointer = _read_sid_payload(pointer_path)
            for key in ('sid_file', 'sid_file_relative'):
                candidate = _candidate_from_pointer_value(pointer.get(key))
                if candidate is not None:
                    return str(candidate)
        except Exception:
            pass

    default_path = default_sid_path(config)
    if default_path.exists():
        return str(default_path)

    if isinstance(checkpoint, dict):
        by_fp = find_sid_by_mapping_fingerprint(config, checkpoint.get('sid_fingerprint'))
        if by_fp is not None:
            return str(by_fp)

    return None


def assign_collision_digit(semantic_codes, initial_capacity=256, auto_expand=False, mode='pctx_one_based'):

    mode = str(mode).lower()
    if mode not in {'pctx_one_based', 'tiger_zero_based'}:
        raise ValueError('collision_assignment_mode must be pctx_one_based or tiger_zero_based')
    groups = defaultdict(list)
    for item_id, codes in semantic_codes.items():
        prefix = tuple(int(x) for x in codes)
        if len(prefix) != 3:
            raise ValueError('Semantic RQ code must contain exactly three digits')
        groups[prefix].append(int(item_id))
    max_group = max((len(items) for items in groups.values()), default=1)
    capacity = int(initial_capacity)
    required = max_group + (1 if mode == 'pctx_one_based' else 0)
    if required > capacity:
        if not auto_expand:
            raise RuntimeError('Largest collision group=%d cannot fit mode=%s capacity=%d' % (max_group, mode, capacity))
        capacity = required
    start_rank = 1 if mode == 'pctx_one_based' else 0
    item2tokens = {}
    for prefix, items in sorted(groups.items()):
        for conflict_index, item_id in enumerate(sorted(items), start=start_rank):
            item2tokens[str(item_id)] = list(prefix) + [int(conflict_index)]
    return item2tokens, capacity, max_group


def collision_metrics_from_codes(code_tensor):
    codes = code_tensor.detach().cpu().numpy().astype('int64')
    groups = defaultdict(int)
    for row in codes:
        groups[tuple(int(x) for x in row.tolist())] += 1
    n_items = int(codes.shape[0])
    unique_prefixes = len(groups)
    collision_groups = sum(1 for n in groups.values() if n > 1)
    collided_items = sum(n for n in groups.values() if n > 1)
    max_group = max(groups.values()) if groups else 0
    usage = []
    for level in range(codes.shape[1]):
        usage.append(int(np.unique(codes[:, level]).size))
    return {
        'num_items': n_items,
        'unique_semantic_prefixes': unique_prefixes,
        'collided_extra_items': n_items - unique_prefixes,
        'collision_rate': float(n_items - unique_prefixes) / float(max(n_items, 1)),
        'collision_groups': collision_groups,
        'collided_items': collided_items,
        'max_collision_group': int(max_group),
        'codebook_usage': usage,
    }


@torch.no_grad()
def rqvae_checkpoint_selection_key(metrics, policy):

    policy = str(policy).lower()
    usage = [int(x) for x in metrics.get('codebook_usage', [])]
    usage_sum = int(sum(usage))
    collision_tail = (
        float(metrics['collision_rate']),
        int(metrics['max_collision_group']),
        int(metrics['collision_groups']),
        float(metrics['reconstruction_mse']),
    )
    if policy == 'best_collision':
        return collision_tail
    if policy in {'best_usage_then_collision', 'best_usage_collision', 'usage_then_collision'}:
        return (-usage_sum,) + collision_tail
    raise ValueError(
        'Unsupported rqvae_checkpoint_selection=%r; expected best_collision, '
        'best_usage_then_collision, or final' % policy
    )


def rqvae_selection_policy_text(policy):
    policy = str(policy).lower()
    if policy == 'best_collision':
        return 'min(collision_rate,max_group,collision_groups,reconstruction_mse)'
    if policy in {'best_usage_then_collision', 'best_usage_collision', 'usage_then_collision'}:
        return 'max(sum(codebook_usage)),then min(collision_rate,max_group,collision_groups,reconstruction_mse)'
    if policy == 'final':
        return 'final_epoch'
    raise ValueError('Unsupported rqvae_checkpoint_selection=%r' % policy)


def evaluate_rqvae_collision(rqvae, tensor, batch_size):
    was_training = rqvae.training
    rqvae.eval()
    code_batches = []
    reconstruction_total = 0.0
    seen = 0
    for start in range(0, tensor.shape[0], int(batch_size)):
        batch = tensor[start:start + int(batch_size)]
        reconstructed, _, _ = rqvae(batch)
        reconstruction_total += float(F.mse_loss(reconstructed, batch, reduction='sum').detach().cpu())
        seen += int(batch.shape[0] * batch.shape[1])
        code_batches.append(rqvae.encode(batch).cpu())
    code_tensor = torch.cat(code_batches, dim=0)
    metrics = collision_metrics_from_codes(code_tensor)
    metrics['reconstruction_mse'] = reconstruction_total / float(max(seen, 1))
    if was_training:
        rqvae.train()
    return metrics, code_tensor


def _signature_payload(config):
    return {
        'backend': 'pctx_nn_rqvae',
        'sentence_model': str(config['sent_emb_model']),
        'metadata_fields': list(config['semantic_metadata_fields']),
        'sent_emb_batch_size': int(config['sent_emb_batch_size']),
        'semantic_pca_dim': int(config['semantic_pca_dim']),
        'semantic_pca_whiten': bool(config.get('semantic_pca_whiten', True)),
        'semantic_l2_normalize': bool(config.get('semantic_l2_normalize', False)),
        'semantic_l2_normalize_after_pca': bool(config.get('semantic_l2_normalize_after_pca', False)),
        'rqvae_hidden_sizes': [int(x) for x in config['rqvae_hidden_sizes']],
        'rqvae_dropout': float(config['rqvae_dropout']),
        'rqvae_ema_decay': float(config['rqvae_ema_decay']),
        'rqvae_batch_size': int(config['rqvae_batch_size']),
        'rqvae_epochs': int(config['rqvae_epochs']),
        'rqvae_lr': float(config['rqvae_lr']),
        'rqvae_optimizer': str(config.get('rqvae_optimizer', 'adagrad')).lower(),
        'rqvae_beta': float(config['rqvae_beta']),
        'rqvae_low_usage_threshold': int(config['rqvae_low_usage_threshold']),
        'rq_n_codebooks': int(config['rq_n_codebooks']),
        'rq_codebook_size': int(config['rq_codebook_size']),
        'collision_codebook_size': int(config['collision_codebook_size']),
        'collision_assignment_mode': str(config.get('collision_assignment_mode', 'pctx_one_based')),
        'rqvae_checkpoint_selection': str(config.get('rqvae_checkpoint_selection', 'best_collision')),
        'rqvae_eval_interval': int(config.get('rqvae_eval_interval', 100)),
        'tokenizer_seed': int(config.get('tokenizer_seed', 2024)),
        'use_semantic_mlp_for_sid': bool(config.get('use_semantic_mlp_for_sid', False)),
        'semantic_mlp_hidden_sizes': [int(x) for x in config.get('semantic_mlp_hidden_sizes', [])],
        'semantic_encoder_checkpoint_sha256': (sha256_file(config.get('semantic_encoder_checkpoint')) if bool(config.get('use_semantic_mlp_for_sid', False)) and config.get('semantic_encoder_checkpoint') not in (None, '', 'null', 'none') and Path(str(config.get('semantic_encoder_checkpoint'))).exists() else 'missing'),
    }


def tokenizer_config_fingerprint(config):
    raw = json.dumps(_signature_payload(config), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def default_sid_path(config):
    dataset = str(config['dataset'])
    cache_dir = Path(str(config['sid_cache_dir'])) / dataset
    fingerprint = tokenizer_config_fingerprint(config)[:12]
    name = (
        'sentence-t5_pca128_pctx-nn-rqvae_3x256_collision256_%s.sid.json'
        % fingerprint
    )
    explicit = config.get('sid_file')
    if explicit not in (None, '', 'null', 'none'):
        return Path(str(explicit)).expanduser()
    return cache_dir / name


def _load_existing_generated_sid(path, config, item_path):
    with open(path, 'r', encoding='utf-8') as handle:
        payload = json.load(handle)
    expected = tokenizer_config_fingerprint(config)
    actual = payload.get('tokenizer_config_fingerprint')
    if actual is not None and str(actual) != expected:
        raise ValueError(
            'Cached SID tokenizer fingerprint mismatch. Delete/refresh the SID cache: %s' % path
        )
    expected_item_sha = sha256_file(item_path)
    actual_item_sha = payload.get('item_metadata_sha256')
    if actual_item_sha is not None and str(actual_item_sha) != expected_item_sha:
        raise ValueError('Cached SID item metadata fingerprint mismatch. Use --force: %s' % path)
    return payload


def prepare_sid_assets(config, force=False):
    config = prepare_data(config)
    validate_pctx_rqvae_config(config)
    set_seed(config.get('tokenizer_seed', 2024), bool(config.get('reproducibility', True)))
    dataset = str(config['dataset'])
    cache_dir = Path(str(config['sid_cache_dir'])) / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    sid_path = default_sid_path(config)
    item_path = Path(config['data_dir']) / ('%s.item.json' % dataset)
    if sid_path.exists() and not force:
        _load_existing_generated_sid(sid_path, config, item_path)
        write_active_sid_pointer(config, sid_path)
        return str(sid_path), config

    if not force and copy_reused_sid_cache_if_requested(config, sid_path, cache_dir, item_path):
        _load_existing_generated_sid(sid_path, config, item_path)
        write_active_sid_pointer(config, sid_path)
        return str(sid_path), config

    if bool(config.get('require_reuse_sid_cache', False)):
        raise RuntimeError(
            'require_reuse_sid_cache=true, but the original TIGER_2014/Pctx SID cache could not be reused. '
            'Check reuse_sid_cache_dir/reuse_sid_file and do not rerun sentence-t5/PCA/RQ-VAE.'
        )

    with open(item_path, 'r', encoding='utf-8') as handle:
        item_metadata = json.load(handle)
    item_ids = sorted(int(x) for x in item_metadata.keys())
    zero_based = list(range(len(item_ids)))
    one_based = list(range(1, len(item_ids) + 1))
    if item_ids not in (zero_based, one_based):
        raise ValueError('Item IDs must be contiguous and either 0-based or ActionPiece-style 1-based')
    fields = list(config['semantic_metadata_fields'])
    texts = [metadata_to_text(item_metadata[str(item_id)], fields) for item_id in item_ids]

    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA

    signature = tokenizer_config_fingerprint(config)
    model_name = str(config['sent_emb_model'])
    sentence_model = SentenceTransformer(model_name, device=str(config.get('sentence_device', 'cuda')))
    embeddings = sentence_model.encode(
        texts,
        batch_size=int(config['sent_emb_batch_size']),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(config.get('semantic_l2_normalize', False)),
    ).astype('float32')
    np.save(cache_dir / ('sentence_embeddings_%s.npy' % signature[:12]), embeddings)

    pca_dim = int(config['semantic_pca_dim'])
    if bool(config.get('use_semantic_mlp_for_sid', False)):



        vectors = _project_sentence_embeddings_with_pretrained_mlp(config, embeddings, cache_dir, signature)
        semantic_source = 'pretrained_sentence_t5_pca_mlp_128'
    else:
        if not (0 < pca_dim <= embeddings.shape[1]):
            raise ValueError('semantic_pca_dim must be in [1, embedding_dim]')
        if pca_dim < embeddings.shape[1]:
            pca = PCA(
                n_components=pca_dim,
                whiten=bool(config.get('semantic_pca_whiten', True)),
                random_state=int(config.get('tokenizer_seed', 2024)),
            )
            vectors = pca.fit_transform(embeddings).astype('float32')
            np.save(cache_dir / ('pca_components_%s.npy' % signature[:12]), pca.components_.astype('float32'))
            np.save(cache_dir / ('pca_mean_%s.npy' % signature[:12]), pca.mean_.astype('float32'))
        else:
            vectors = embeddings
        if bool(config.get('semantic_l2_normalize_after_pca', False)):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.clip(norms, 1.0e-12, None)
        semantic_source = 'pca_sentence_t5_128'
    semantic_vector_path = cache_dir / ('semantic_vectors_%s.npy' % signature[:12])
    np.save(semantic_vector_path, vectors.astype('float32'))

    device = torch.device(str(config.get('rqvae_device', 'cuda')) if torch.cuda.is_available() else 'cpu')
    tensor = torch.tensor(vectors, dtype=torch.float32, device=device)
    all_hidden_sizes = [int(tensor.shape[1])] + [int(x) for x in config['rqvae_hidden_sizes']]
    rqvae = RQVAEModel(
        hidden_sizes=all_hidden_sizes,
        n_codebooks=int(config['rq_n_codebooks']),
        codebook_size=int(config['rq_codebook_size']),
        dropout=float(config['rqvae_dropout']),
        low_usage_threshold=int(config['rqvae_low_usage_threshold']),
        decay=float(config['rqvae_ema_decay']),
        kmeans_seed=int(config.get('tokenizer_seed', 2024)),
    ).to(device)
    rqvae.generate_codebook(tensor, device)
    if str(config.get('rqvae_optimizer', 'adagrad')).lower() != 'adagrad':
        raise ValueError('This project uses Adagrad for the neural RQ-VAE')
    optimizer = torch.optim.Adagrad(rqvae.parameters(), lr=float(config['rqvae_lr']))
    loader = DataLoader(TensorDataset(tensor.detach().cpu()), batch_size=int(config['rqvae_batch_size']), shuffle=True, pin_memory=torch.cuda.is_available())
    beta = float(config['rqvae_beta'])
    epochs = int(config['rqvae_epochs'])
    log_interval = max(int(config.get('rqvae_log_interval', 500)), 1)
    eval_interval = max(int(config.get('rqvae_eval_interval', 100)), 1)
    prefix = signature[:12]
    selection = str(config.get('rqvae_checkpoint_selection', 'best_collision')).lower()
    if selection == 'best_collision':
        best_path = cache_dir / ('pctx_rqvae_best_collision_%s.pth' % prefix)
        history_path = cache_dir / ('rqvae_collision_history_%s.json' % prefix)
        best_log_tag = 'best-collision'
    elif selection in {'best_usage_then_collision', 'best_usage_collision', 'usage_then_collision'}:
        selection = 'best_usage_then_collision'
        best_path = cache_dir / ('pctx_rqvae_best_usage_then_collision_%s.pth' % prefix)
        history_path = cache_dir / ('rqvae_usage_then_collision_history_%s.json' % prefix)
        best_log_tag = 'best-usage-then-collision'
    elif selection == 'final':
        best_path = cache_dir / ('pctx_rqvae_best_collision_%s.pth' % prefix)
        history_path = cache_dir / ('rqvae_collision_history_%s.json' % prefix)
        best_log_tag = 'best-collision'
    else:
        raise ValueError(
            'Unsupported rqvae_checkpoint_selection=%r; expected best_collision, '
            'best_usage_then_collision, or final' % selection
        )
    final_path = cache_dir / ('pctx_rqvae_final_%s.pth' % prefix)
    best_key = None
    best_metrics = None
    collision_history = []

    rqvae.train()
    for epoch in tqdm(range(1, epochs + 1), desc='%s RQ-VAE' % str(config.get('model_name', 'RQ-VAE'))):
        total = reconstruction_total = quant_total = unused_total = 0.0
        for (batch_cpu,) in loader:
            batch = batch_cpu.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, quant_loss, unused = rqvae(batch)
            reconstruction = F.mse_loss(reconstructed, batch, reduction='mean')
            loss = reconstruction + beta * quant_loss
            loss.backward(); optimizer.step()
            total += float(loss.detach().cpu())
            reconstruction_total += float(reconstruction.detach().cpu())
            quant_total += float(quant_loss.detach().cpu())
            unused_total += float(unused)
        denominator = max(len(loader), 1)
        if epoch % log_interval == 0 or epoch == 1 or epoch == epochs:
            logging.info('[RQ-VAE] epoch %d/%d loss=%.6f reconstruction=%.6f quantization=%.6f unused_codes=%.3f',
                         epoch, epochs, total/denominator, reconstruction_total/denominator,
                         quant_total/denominator, unused_total/denominator)
        if epoch % eval_interval == 0 or epoch == 1 or epoch == epochs:
            metrics, _ = evaluate_rqvae_collision(rqvae, tensor, int(config['rqvae_batch_size']))
            metrics['epoch'] = epoch
            collision_history.append(metrics)
            metrics['usage_sum'] = int(sum(int(x) for x in metrics['codebook_usage']))
            key_policy = selection if selection != 'final' else 'best_collision'
            key = rqvae_checkpoint_selection_key(metrics, key_policy)
            logging.info('[RQ-VAE][collision] epoch=%d rate=%.8f unique=%d/%d groups=%d max_group=%d usage=%s usage_sum=%d recon=%.8f',
                         epoch, metrics['collision_rate'], metrics['unique_semantic_prefixes'], metrics['num_items'],
                         metrics['collision_groups'], metrics['max_collision_group'], metrics['codebook_usage'],
                         metrics['usage_sum'], metrics['reconstruction_mse'])
            if best_key is None or key < best_key:
                best_key, best_metrics = key, dict(metrics)
                torch.save({'model_state': rqvae.state_dict(), 'hidden_sizes': all_hidden_sizes,
                            'tokenizer_config_fingerprint': signature, 'epoch': epoch,
                            'collision_metrics': best_metrics, 'selection_policy': rqvae_selection_policy_text(key_policy),
                            'selection_key': list(key)}, best_path)
                logging.info('[RQ-VAE][%s] updated usage_sum=%d collision_rate=%.8f checkpoint=%s',
                             best_log_tag, metrics['usage_sum'], metrics['collision_rate'], best_path)

    final_metrics, _ = evaluate_rqvae_collision(rqvae, tensor, int(config['rqvae_batch_size']))
    final_metrics['usage_sum'] = int(sum(int(x) for x in final_metrics['codebook_usage']))
    torch.save({'model_state': rqvae.state_dict(), 'hidden_sizes': all_hidden_sizes,
                'tokenizer_config_fingerprint': signature, 'epoch': epochs,
                'collision_metrics': final_metrics}, final_path)
    with open(history_path, 'w', encoding='utf-8') as handle:
        json.dump({'selection_policy': rqvae_selection_policy_text(selection),
                   'best_checkpoint': str(best_path), 'final_checkpoint': str(final_path),
                   'best_metrics': best_metrics, 'final_metrics': final_metrics,
                   'history': collision_history}, handle, indent=2)

    selected_path = final_path if selection == 'final' else best_path
    selected = safe_torch_load(selected_path, map_location=device)
    rqvae.load_state_dict(selected['model_state'], strict=True)
    selected_metrics, code_tensor = evaluate_rqvae_collision(rqvae, tensor, int(config['rqvae_batch_size']))
    selected_metrics['usage_sum'] = int(sum(int(x) for x in selected_metrics['codebook_usage']))
    logging.info('[RQ-VAE][selected] policy=%s checkpoint=%s epoch=%s usage=%s usage_sum=%d collision_rate=%.8f',
                 selection, selected_path, selected.get('epoch'), selected_metrics['codebook_usage'],
                 selected_metrics['usage_sum'], selected_metrics['collision_rate'])

    semantic_codes = {int(item_id): [int(x) for x in code_tensor[row].tolist()] for row, item_id in enumerate(item_ids)}
    collision_mode = str(config.get('collision_assignment_mode', 'pctx_one_based')).lower()
    item2tokens, collision_capacity, max_group = assign_collision_digit(
        semantic_codes, initial_capacity=int(config['collision_codebook_size']),
        auto_expand=bool(config.get('auto_expand_collision_codebook', False)), mode=collision_mode)
    if collision_capacity != 256:
        raise ValueError('This project requires collision capacity 256')

    payload = {
        'item2tokens': item2tokens,
        'codebook_size': [256, 256, 256, 256],
        'n_codebooks': 4,
        'tokenizer': ('deget_semenc_mlp_rqvae' if bool(config.get('use_semantic_mlp_for_sid', False)) else 'tiger_semantic_rqvae'),
        'fit_scope': 'all_catalog_item_content_vectors',
        'collaborative_embedding_used': False,
        'semantic_source': semantic_source,
        'semantic_encoder_checkpoint': str(config.get('semantic_encoder_checkpoint')) if bool(config.get('use_semantic_mlp_for_sid', False)) else None,
        'encoder_semantic_vectors_saved': True,
        'metadata_fields': fields,
        'sentence_model': model_name,
        'semantic_pca_dim': pca_dim,
        'semantic_vector_file': semantic_vector_path.name,
        'semantic_pca_whiten': bool(config.get('semantic_pca_whiten', True)),
        'rqvae_parameters': _signature_payload(config),
        'rqvae_checkpoint_selection': selection,
        'rqvae_selected_checkpoint': selected_path.name,
        'rqvae_selected_epoch': selected.get('epoch'),
        'rqvae_selected_collision_metrics': selected_metrics,
        'rqvae_selection_policy': rqvae_selection_policy_text(selection),
        'rqvae_selected_usage_sum': selected_metrics['usage_sum'],
        'rqvae_best_collision_checkpoint': (best_path.name if selection == 'best_collision' else None),
        'rqvae_best_usage_then_collision_checkpoint': (best_path.name if selection == 'best_usage_then_collision' else None),
        'rqvae_final_checkpoint': final_path.name,
        'rqvae_collision_history_file': history_path.name,
        'tokenizer_config_fingerprint': signature,
        'item_metadata_sha256': sha256_file(item_path),
        'max_collision_group': max_group,
        'collision_assignment_mode': collision_mode,
        'collision_assignment': ('Pctx 1-based ascending item-ID occurrence; singleton=1' if collision_mode == 'pctx_one_based' else 'TIGER 0-based ascending item-ID occurrence; singleton=0'),
        'mapping_fingerprint': json_fingerprint(item2tokens),
    }
    sid_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sid_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    write_active_sid_pointer(config, sid_path)
    logging.info('Saved SID file to %s', sid_path)
    logging.info('Wrote active SID pointer to %s', _active_sid_pointer_path(config))
    return str(sid_path), config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', default='config2014.yaml')
    parser.add_argument('--force', action='store_true')
    args, unknown = parser.parse_known_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    config = apply_environment_overrides(load_config(args.config_file))
    config = apply_overrides(config, unknown)
    set_seed(config.get('tokenizer_seed', 2024), bool(config.get('reproducibility', True)))
    path, _ = prepare_sid_assets(config, force=args.force)
    print(path)


if __name__ == '__main__':
    main()
