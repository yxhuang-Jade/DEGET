import argparse
import json
import logging
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import T5Config, T5ForConditionalGeneration, get_cosine_schedule_with_warmup

from data_utils import metadata_to_text, prepare_data
from utils import apply_environment_overrides, load_config, apply_overrides, set_seed, setup_logging, sha256_file


class SemanticProjectionMLP(nn.Module):

    def __init__(self, input_dim, hidden_sizes, dropout=0.0):
        super().__init__()
        sizes = [int(input_dim)] + [int(x) for x in hidden_sizes]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.GELU())
                if float(dropout) > 0.0:
                    layers.append(nn.Dropout(float(dropout)))
        self.net = nn.Sequential(*layers)
        self.output_dim = sizes[-1]

    def forward(self, x):
        return self.net(x)


class PrefixDataset(Dataset):
    def __init__(self, config, split, item_to_row):
        self.max_len = int(config['max_item_seq_len'])
        path = Path(config['data_dir']) / ('%s.inter.json' % config['dataset'])
        with open(path, 'r', encoding='utf-8') as handle:
            interactions = json.load(handle)
        samples = []
        for user, seq in interactions.items():
            user_id = int(user)
            seq = [int(x) for x in seq if int(x) in item_to_row]
            if len(seq) < 3:
                continue
            if split == 'train':
                train_seq = seq[:-2]
                for idx in range(1, len(train_seq)):
                    samples.append((user_id, train_seq[:idx][-self.max_len:], train_seq[idx]))
            elif split == 'valid':
                samples.append((user_id, seq[:-2][-self.max_len:], seq[-2]))
            elif split == 'test':
                samples.append((user_id, seq[:-1][-self.max_len:], seq[-1]))
            else:
                raise ValueError(split)
        self.samples = samples
        self.item_to_row = item_to_row

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        user_id, hist, target = self.samples[idx]
        rows = [self.item_to_row[int(x)] for x in hist]
        return user_id, rows, self.item_to_row[int(target)]


def collate_prefix(batch, max_len):
    rows = torch.full((len(batch), max_len), -1, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    user_ids = torch.empty((len(batch),), dtype=torch.long)
    targets = torch.empty((len(batch),), dtype=torch.long)
    for b, (user_id, hist, target) in enumerate(batch):
        hist = hist[-max_len:]
        if hist:
            rows[b, :len(hist)] = torch.tensor(hist, dtype=torch.long)
            mask[b, :len(hist)] = 1
        user_ids[b] = int(user_id)
        targets[b] = int(target)
    return {'user_ids': user_ids, 'history_rows': rows, 'history_mask': mask, 'target_rows': targets}


class SemanticEncoderRecModel(nn.Module):

    def __init__(self, config, item_pca_embeddings):
        super().__init__()
        raw = torch.tensor(item_pca_embeddings, dtype=torch.float32)
        self.register_buffer('item_pca_embeddings', raw, persistent=False)
        self.n_items = int(raw.shape[0])
        self.d_model = int(config['d_model'])
        hidden = [int(x) for x in config.get('semantic_mlp_hidden_sizes', [2048, 1024, 512, 256, 128])]
        if hidden[-1] != self.d_model:
            raise ValueError('semantic_mlp_hidden_sizes must end with d_model=%d' % self.d_model)
        self.semantic_mlp = SemanticProjectionMLP(raw.shape[1], hidden, float(config.get('semantic_mlp_dropout', 0.0)))
        t5_config = T5Config(
            num_layers=int(config['num_layers']),
            num_decoder_layers=int(config['num_decoder_layers']),
            d_model=int(config['d_model']),
            d_ff=int(config['d_ff']),
            num_heads=int(config['num_heads']),
            d_kv=int(config['d_kv']),
            dropout_rate=float(config['dropout_rate']),
            activation_function=str(config['activation_function']),
            feed_forward_proj=str(config['feed_forward_proj']),
            vocab_size=8,
            pad_token_id=0,
            eos_token_id=1,
            decoder_start_token_id=0,
            n_positions=int(config['max_item_seq_len']) + 2,
        )
        self.encoder = T5ForConditionalGeneration(t5_config).encoder
        self.n_user_tokens = int(config.get('n_user_tokens', 1))
        if self.n_user_tokens < 1:
            raise ValueError('n_user_tokens must be positive')
        self.user_token_mode = str(config.get('user_token_mode', 'hash')).lower()
        if self.user_token_mode != 'hash':
            raise ValueError('DEGET requires user_token_mode=hash')
        self.user_embedding = nn.Embedding(self.n_user_tokens, self.d_model)
        self.eos_embedding = nn.Parameter(torch.zeros(self.d_model))
        nn.init.normal_(self.user_embedding.weight, std=0.02)
        nn.init.normal_(self.eos_embedding, std=0.02)
        self.item_bias = nn.Parameter(torch.zeros(self.n_items))
        self.temperature = float(config.get('semantic_encoder_pretrain_temperature', 1.0))

    def projected_items(self):
        return self.semantic_mlp(self.item_pca_embeddings)

    def forward(self, batch):
        rows = batch['history_rows'].to(self.item_pca_embeddings.device)
        hist_mask = batch['history_mask'].to(self.item_pca_embeddings.device)
        targets = batch['target_rows'].to(self.item_pca_embeddings.device)
        item_vecs = self.projected_items()  
        safe_rows = rows.clamp_min(0)
        hist_emb = item_vecs.index_select(0, safe_rows.view(-1)).view(rows.shape[0], rows.shape[1], -1)
        hist_emb = hist_emb * hist_mask[:, :, None].float()
        B = rows.shape[0]
        user_ids = batch['user_ids'].to(rows.device).remainder(self.n_user_tokens)
        user = self.user_embedding(user_ids).unsqueeze(1)
        eos = self.eos_embedding.view(1, 1, -1).expand(B, 1, -1)
        inputs = torch.cat([user, hist_emb, eos], dim=1)
        attention_mask = torch.cat([
            torch.ones(B, 1, dtype=torch.long, device=rows.device),
            hist_mask.long(),
            torch.ones(B, 1, dtype=torch.long, device=rows.device),
        ], dim=1)
        enc = self.encoder(inputs_embeds=inputs, attention_mask=attention_mask, return_dict=True).last_hidden_state
        last_idx = attention_mask.sum(dim=1) - 1
        h_last = enc[torch.arange(B, device=rows.device), last_idx]
        logits = torch.matmul(h_last, item_vecs.t()) / max(self.temperature, 1.0e-6) + self.item_bias
        loss = F.cross_entropy(logits, targets)
        return loss, logits


def _load_or_build_sentence_embeddings(config, item_ids, item_metadata, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = sha256_file(Path(config['data_dir']) / ('%s.item.json' % config['dataset']))[:12]
    path = cache_dir / ('sentence_embeddings_semenc_%s.npy' % signature)
    if path.exists():
        return np.load(path).astype('float32'), path
    from sentence_transformers import SentenceTransformer
    fields = list(config['semantic_metadata_fields'])
    texts = [metadata_to_text(item_metadata[str(i)], fields) for i in item_ids]
    model = SentenceTransformer(str(config['sent_emb_model']), device=str(config.get('sentence_device', 'cuda')))
    emb = model.encode(
        texts,
        batch_size=int(config['sent_emb_batch_size']),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=bool(config.get('semantic_l2_normalize', False)),
    ).astype('float32')
    np.save(path, emb)
    return emb, path


def _fit_or_load_pca_embeddings(config, raw_embeddings, cache_dir, signature):

    from sklearn.decomposition import PCA

    pca_dim = int(config.get('semantic_pca_dim', 128))
    if pca_dim <= 0 or pca_dim > raw_embeddings.shape[1]:
        raise ValueError('semantic_pca_dim must be in [1, raw_sentence_embedding_dim]')

    emb_path = cache_dir / ('sentence_pca_embeddings_semenc_%s.npy' % signature)
    comp_path = cache_dir / ('sentence_pca_components_semenc_%s.npy' % signature)
    mean_path = cache_dir / ('sentence_pca_mean_semenc_%s.npy' % signature)
    var_path = cache_dir / ('sentence_pca_explained_variance_semenc_%s.npy' % signature)

    if emb_path.exists() and comp_path.exists() and mean_path.exists() and var_path.exists():
        return (
            np.load(emb_path).astype('float32'),
            {
                'components': np.load(comp_path).astype('float32'),
                'mean': np.load(mean_path).astype('float32'),
                'explained_variance': np.load(var_path).astype('float32'),
                'whiten': bool(config.get('semantic_pca_whiten', True)),
                'embedding_file': str(emb_path),
                'components_file': str(comp_path),
                'mean_file': str(mean_path),
                'explained_variance_file': str(var_path),
            },
        )

    pca = PCA(
        n_components=pca_dim,
        whiten=bool(config.get('semantic_pca_whiten', True)),
        random_state=int(config.get('tokenizer_seed', 2024)),
    )
    vectors = pca.fit_transform(raw_embeddings).astype('float32')
    if bool(config.get('semantic_l2_normalize_after_pca', False)):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.clip(norms, 1.0e-12, None)
        vectors = vectors.astype('float32')
    np.save(emb_path, vectors)
    np.save(comp_path, pca.components_.astype('float32'))
    np.save(mean_path, pca.mean_.astype('float32'))
    np.save(var_path, pca.explained_variance_.astype('float32'))
    return vectors, {
        'components': pca.components_.astype('float32'),
        'mean': pca.mean_.astype('float32'),
        'explained_variance': pca.explained_variance_.astype('float32'),
        'whiten': bool(config.get('semantic_pca_whiten', True)),
        'embedding_file': str(emb_path),
        'components_file': str(comp_path),
        'mean_file': str(mean_path),
        'explained_variance_file': str(var_path),
    }


@torch.no_grad()
def evaluate(model, loader, topk):
    model.eval()
    maxk = max(int(k) for k in topk)
    hits = {int(k): [] for k in topk}
    ndcgs = {int(k): [] for k in topk}
    device = next(model.parameters()).device
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        _, logits = model(batch)
        target = batch['target_rows']
        top = torch.topk(logits, k=maxk, dim=-1).indices
        for k in topk:
            k = int(k)
            pred = top[:, :k]
            eq = pred.eq(target[:, None])
            hit = eq.any(dim=1).float()
            ranks = torch.where(eq, torch.arange(1, k + 1, device=device).float()[None, :], torch.zeros_like(pred, dtype=torch.float32))
            rank = ranks.max(dim=1).values
            ndcg = torch.where(rank > 0, 1.0 / torch.log2(rank + 1.0), torch.zeros_like(rank))
            hits[k].append(hit.cpu())
            ndcgs[k].append(ndcg.cpu())
    metrics = {}
    for k in topk:
        k = int(k)
        metrics['recall@%d' % k] = float(torch.cat(hits[k]).mean()) if hits[k] else 0.0
        metrics['ndcg@%d' % k] = float(torch.cat(ndcgs[k]).mean()) if ndcgs[k] else 0.0
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', default='config_DE.yaml')
    args, unknown = parser.parse_known_args()
    config = apply_environment_overrides(load_config(args.config_file))
    config = apply_overrides(config, unknown)
    config = prepare_data(config)
    set_seed(config.get('rand_seed', 2024), bool(config.get('reproducibility', True)))
    out_dir = Path(str(config.get('semantic_encoder_pretrain_dir', './artifacts/semantic_encoder')))
    out_dir.mkdir(parents=True, exist_ok=True)
    _, logger = setup_logging(str(out_dir / 'log'), str(config.get('model_name', 'semantic_encoder_pretrain')))
    item_path = Path(config['data_dir']) / ('%s.item.json' % config['dataset'])
    with open(item_path, 'r', encoding='utf-8') as handle:
        item_metadata = json.load(handle)
    item_ids = sorted(int(x) for x in item_metadata.keys())
    item_to_row = {item: row for row, item in enumerate(item_ids)}
    raw_embeddings, sentence_path = _load_or_build_sentence_embeddings(config, item_ids, item_metadata, out_dir)
    pca_signature = sha256_file(item_path)[:12]
    pca_embeddings, pca_info = _fit_or_load_pca_embeddings(config, raw_embeddings, out_dir, pca_signature)
    train_set = PrefixDataset(config, 'train', item_to_row)
    valid_set = PrefixDataset(config, 'valid', item_to_row)
    test_set = PrefixDataset(config, 'test', item_to_row)
    max_len = int(config['max_item_seq_len'])
    workers = int(config.get('num_proc', 0))
    train_loader = DataLoader(
        train_set,
        batch_size=int(config.get('semantic_encoder_pretrain_batch_size', 256)),
        shuffle=True,
        collate_fn=lambda b: collate_prefix(b, max_len),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=int(config.get('semantic_encoder_pretrain_eval_batch_size', 256)),
        shuffle=False,
        collate_fn=lambda b: collate_prefix(b, max_len),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=int(config.get('semantic_encoder_pretrain_eval_batch_size', 256)),
        shuffle=False,
        collate_fn=lambda b: collate_prefix(b, max_len),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SemanticEncoderRecModel(config, pca_embeddings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get('semantic_encoder_pretrain_lr', 0.003)), weight_decay=float(config.get('semantic_encoder_pretrain_weight_decay', 0.05)))
    epochs = int(config.get('semantic_encoder_pretrain_epochs', 100))
    total_steps = max(1, epochs * max(1, len(train_loader)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=min(int(config.get('warmup_steps', 10000)), total_steps // 2), num_training_steps=total_steps)
    topk = [int(k) for k in config.get('semantic_encoder_pretrain_topk', [5,10,20])]
    val_metric = str(config.get('semantic_encoder_pretrain_val_metric', 'ndcg@10'))
    patience = int(config.get('semantic_encoder_pretrain_patience', 10))
    eval_interval = int(config.get('semantic_encoder_pretrain_eval_interval', 1))
    eval_delay = int(config.get('semantic_encoder_pretrain_val_delay', 0))
    best = -1.0
    best_epoch = 0
    best_path = Path(str(config.get('semantic_encoder_checkpoint', out_dir / 'best.pth')))
    best_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in tqdm(train_loader, desc='Semantic encoder pretrain epoch %d' % epoch):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get('max_grad_norm', 1.0)))
            optimizer.step()
            scheduler.step()
            total += float(loss.detach().cpu())
        do_eval = epoch > eval_delay and epoch % eval_interval == 0
        if do_eval:
            metrics = evaluate(model, valid_loader, topk)
            score = float(metrics.get(val_metric, 0.0))
            logger.info('[SemanticEncoderPretrain] epoch=%d train_loss=%.6f valid=%s', epoch, total / max(1, len(train_loader)), metrics)
            if score > best:
                best = score
                best_epoch = epoch
                enc_state = {k: v.detach().cpu() for k, v in model.encoder.state_dict().items() if not k.startswith('embed_tokens.')}
                torch.save({
                    'semantic_mlp_state': model.semantic_mlp.state_dict(),
                    'encoder_state': enc_state,
                    'user_embedding': model.user_embedding.weight[0].detach().cpu(),
                    'user_embedding_table': model.user_embedding.weight.detach().cpu(),
                    'n_user_tokens': model.n_user_tokens,
                    'user_token_mode': model.user_token_mode,
                    'eos_embedding': model.eos_embedding.detach().cpu(),
                    'item_bias': model.item_bias.detach().cpu(),
                    'd_model': int(config['d_model']),
                    'raw_embedding_dim': int(raw_embeddings.shape[1]),
                    'semantic_mlp_input': 'sentence_t5_pca',
                    'pca_embedding_dim': int(pca_embeddings.shape[1]),
                    'semantic_pca_dim': int(config.get('semantic_pca_dim', 128)),
                    'semantic_pca_whiten': bool(config.get('semantic_pca_whiten', True)),
                    'semantic_l2_normalize_after_pca': bool(config.get('semantic_l2_normalize_after_pca', False)),
                    'pca_components': torch.tensor(pca_info['components'], dtype=torch.float32),
                    'pca_mean': torch.tensor(pca_info['mean'], dtype=torch.float32),
                    'pca_explained_variance': torch.tensor(pca_info['explained_variance'], dtype=torch.float32),
                    'semantic_mlp_hidden_sizes': [int(x) for x in config.get('semantic_mlp_hidden_sizes', [2048,1024,512,256,128])],
                    'sentence_embedding_file': str(sentence_path),
                    'pca_embedding_file': pca_info['embedding_file'],
                    'pca_components_file': pca_info['components_file'],
                    'pca_mean_file': pca_info['mean_file'],
                    'pca_explained_variance_file': pca_info['explained_variance_file'],
                    'item_ids': item_ids,
                    'item_metadata_sha256': sha256_file(item_path),
                    'best_epoch': int(best_epoch),
                    'best_score': float(best),
                    'best_valid_metrics': metrics,
                    'config': config,
                }, best_path)
                logger.info('[SemanticEncoderPretrain] saved best checkpoint to %s', best_path)
            if epoch - best_epoch >= patience:
                logger.info('[SemanticEncoderPretrain] early stop at epoch=%d best_epoch=%d best_score=%.6f', epoch, best_epoch, best)
                break
        else:
            logger.info('[SemanticEncoderPretrain] epoch=%d train_loss=%.6f validation skipped by eval schedule', epoch, total / max(1, len(train_loader)))

    if not best_path.exists():

        best_epoch = epoch
        best = -1.0
        enc_state = {k: v.detach().cpu() for k, v in model.encoder.state_dict().items() if not k.startswith('embed_tokens.')}
        torch.save({
            'semantic_mlp_state': model.semantic_mlp.state_dict(),
            'encoder_state': enc_state,
            'user_embedding': model.user_embedding.weight[0].detach().cpu(),
                    'user_embedding_table': model.user_embedding.weight.detach().cpu(),
                    'n_user_tokens': model.n_user_tokens,
                    'user_token_mode': model.user_token_mode,
            'eos_embedding': model.eos_embedding.detach().cpu(),
            'item_bias': model.item_bias.detach().cpu(),
            'd_model': int(config['d_model']),
            'raw_embedding_dim': int(raw_embeddings.shape[1]),
            'semantic_mlp_input': 'sentence_t5_pca',
            'pca_embedding_dim': int(pca_embeddings.shape[1]),
            'semantic_pca_dim': int(config.get('semantic_pca_dim', 128)),
            'semantic_pca_whiten': bool(config.get('semantic_pca_whiten', True)),
            'semantic_l2_normalize_after_pca': bool(config.get('semantic_l2_normalize_after_pca', False)),
            'pca_components': torch.tensor(pca_info['components'], dtype=torch.float32),
            'pca_mean': torch.tensor(pca_info['mean'], dtype=torch.float32),
            'pca_explained_variance': torch.tensor(pca_info['explained_variance'], dtype=torch.float32),
            'semantic_mlp_hidden_sizes': [int(x) for x in config.get('semantic_mlp_hidden_sizes', [2048,1024,512,256,128])],
            'sentence_embedding_file': str(sentence_path),
            'pca_embedding_file': pca_info['embedding_file'],
            'pca_components_file': pca_info['components_file'],
            'pca_mean_file': pca_info['mean_file'],
            'pca_explained_variance_file': pca_info['explained_variance_file'],
            'item_ids': item_ids,
            'item_metadata_sha256': sha256_file(item_path),
            'best_epoch': int(best_epoch),
            'best_score': float(best),
            'config': config,
        }, best_path)

    try:
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(best_path, map_location=device)
    model.semantic_mlp.load_state_dict(checkpoint['semantic_mlp_state'])
    model.encoder.load_state_dict(checkpoint['encoder_state'], strict=False)
    final_valid = evaluate(model, valid_loader, topk)
    final_test = evaluate(model, test_loader, topk)
    logger.info('[SemanticEncoderPretrain] BEST encoder validation results: %s', final_valid)
    logger.info('[SemanticEncoderPretrain] BEST encoder test results: %s', final_test)
    result_path = out_dir / 'semantic_encoder_pretrain_results.json'
    with open(result_path, 'w', encoding='utf-8') as handle:
        json.dump({
            'best_epoch': int(best_epoch),
            'best_val_score': float(best),
            'val_metric': val_metric,
            'valid_metrics': final_valid,
            'test_metrics': final_test,
            'checkpoint': str(best_path),
            'train_samples': len(train_set),
            'valid_samples': len(valid_set),
            'test_samples': len(test_set),
        }, handle, indent=2, ensure_ascii=False)
    logger.info('[SemanticEncoderPretrain] wrote recommendation metrics to %s', result_path)
    print(str(best_path))


if __name__ == '__main__':
    main()
