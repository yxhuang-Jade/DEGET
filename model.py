from types import SimpleNamespace
from pathlib import Path
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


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



class S1EmbLNEncoderBridge(nn.Module):


    def __init__(self, item_embedding_file, d_model):
        super().__init__()
        item_embedding_file = str(item_embedding_file)
        if item_embedding_file in ('', 'None', 'none', 'null'):
            raise ValueError('use_s1emb_ln_encoder_bridge=true but s1emb_item_embedding_file is empty')
        if not os.path.exists(item_embedding_file):
            raise FileNotFoundError('s1emb_item_embedding_file not found: %s' % item_embedding_file)
        vectors = np.load(item_embedding_file).astype('float32')
        if vectors.ndim != 2:
            raise ValueError('s1emb item embedding matrix must be rank-2, got shape=%r' % (vectors.shape,))
        if int(vectors.shape[1]) != int(d_model):
            raise ValueError('s1emb dim mismatch: file has %d, d_model=%d' % (vectors.shape[1], int(d_model)))
        self.item_embedding_file = item_embedding_file
        self.register_buffer('item_embedding_matrix', torch.tensor(vectors, dtype=torch.float32), persistent=False)
        self.output_norm = nn.LayerNorm(int(d_model))

    @property
    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_ids, attention_mask, s1emb_input_item_ids, encoder_embed_tokens):
        del attention_mask
        if s1emb_input_item_ids is None:
            raise KeyError('S1Emb-LN bridge requires batch["s1emb_input_item_ids"]. Update tokenizer/collator.')
        token_emb = encoder_embed_tokens(input_ids)
        item_ids = s1emb_input_item_ids.to(device=token_emb.device, dtype=torch.long)
        valid = item_ids.ge(0)
        if torch.any(valid):
            max_id = int(item_ids[valid].max().detach().cpu())
            if max_id >= int(self.item_embedding_matrix.shape[0]):
                raise IndexError('s1emb item id %d is outside item_embedding_matrix rows=%d' % (max_id, self.item_embedding_matrix.shape[0]))
        safe_item_ids = item_ids.clamp_min(0)
        item_emb = self.item_embedding_matrix.to(device=token_emb.device, dtype=token_emb.dtype).index_select(0, safe_item_ids.reshape(-1)).view_as(token_emb)
        fused = self.output_norm(token_emb + item_emb)
        return torch.where(valid.unsqueeze(-1), fused, token_emb)

class TIGER(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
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
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.padding_token,
            eos_token_id=tokenizer.eos_token,
            decoder_start_token_id=tokenizer.padding_token,
            n_positions=tokenizer.max_token_seq_len,
        )
        self.t5 = T5ForConditionalGeneration(t5_config)
        self._maybe_separate_encoder_decoder_embeddings()
        self.semantic_mlp = None
        self.semenc_user_embedding = None
        self.semenc_eos_embedding = None
        self.register_buffer('semenc_item_pca_embeddings', None, persistent=False)
        self.register_buffer('semenc_item_id_to_row', None, persistent=False)
        self._init_rlp_special_tokens()
        self._load_semantic_pretrained_encoder_if_requested()
        self._freeze_t5_encoder_if_requested()
        self._freeze_t5_decoder_if_requested()
        self.s1emb_ln_encoder_bridge = None
        self._build_s1emb_ln_encoder_bridge_if_requested()
        self.ranking_temperature = float(config.get('ranking_temperature', 1.0))
        if self.ranking_temperature <= 0.0:
            raise ValueError('ranking_temperature must be positive')
        self.generation_backend = str(config.get('generation_backend', 'custom')).lower()
        self.constraint_mode = str(config.get('constraint_mode', 'none')).lower()
        if self.constraint_mode not in {'none', 'digit', 'trie'}:
            raise ValueError('constraint_mode must be none, digit, or trie')

        self.decoder_prefix_len = 1

    def _maybe_separate_encoder_decoder_embeddings(self):

        if not bool(self.config.get('separate_encoder_decoder_embeddings', True)):
            return
        old = self.t5.encoder.embed_tokens
        enc = nn.Embedding(old.num_embeddings, old.embedding_dim, padding_idx=old.padding_idx)
        with torch.no_grad():
            enc.weight.copy_(old.weight.detach())
        self.t5.encoder.embed_tokens = enc
        try:
            self.t5.encoder.set_input_embeddings(enc)
        except Exception:
            pass
        print('[SemEnc-S3] using separate encoder/decoder token embeddings')

    def _init_one_embedding_table(self, embedding):
        special_ids = list(getattr(self.tokenizer, 'special_token_ids', []))
        if not special_ids:
            return
        with torch.no_grad():
            base_end = int(self.tokenizer.eos_token) + 1
            base_ids = torch.arange(1, base_end, device=embedding.device)
            mean = embedding.index_select(0, base_ids).mean(dim=0)
            task_std = float(self.config.get('task_token_noise_std', 1.0e-5))
            for token_id in [getattr(self.tokenizer, 'next_task_token', None), getattr(self.tokenizer, 'onehop_task_token', None)]:
                if token_id is not None:
                    embedding[token_id].copy_(mean + torch.randn_like(mean) * task_std)

    def _init_rlp_special_tokens(self):

        self._init_one_embedding_table(self.t5.get_input_embeddings().weight)


        enc_embed = getattr(self.t5.encoder, 'embed_tokens', None)
        if enc_embed is not None and enc_embed.weight.data_ptr() != self.t5.get_input_embeddings().weight.data_ptr():
            self._init_one_embedding_table(enc_embed.weight)

    def _semantic_stage_enabled(self):
        stage = str(self.config.get('rlp_train_stage', '')).lower()
        return bool(self.config.get('use_semantic_encoder_inputs', False)) or stage in {
            'semantic_decoder_pretrain',
            's2_semantic_decoder_pretrain',
        }

    def _load_semantic_checkpoint(self):
        ckpt_path = self.config.get('semantic_encoder_checkpoint')
        if ckpt_path in (None, '', 'null', 'none'):
            raise RuntimeError('semantic_encoder_checkpoint is required for SemEnc stages')
        ckpt_path = str(ckpt_path)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError('semantic_encoder_checkpoint not found; run run_pretrain_semantic_encoder.sh first: %s' % ckpt_path)
        try:
            return torch.load(ckpt_path, map_location='cpu', weights_only=False), ckpt_path
        except TypeError:
            return torch.load(ckpt_path, map_location='cpu'), ckpt_path

    def _load_semantic_pretrained_encoder_if_requested(self):
        if not (bool(self.config.get('load_semantic_encoder_to_tiger', False)) or self._semantic_stage_enabled()):
            return
        checkpoint, ckpt_path = self._load_semantic_checkpoint()
        state = checkpoint.get('encoder_state')
        if state is None:
            raise KeyError('semantic encoder checkpoint has no encoder_state: %s' % ckpt_path)
        missing, unexpected = self.t5.encoder.load_state_dict(state, strict=False)
        disallowed_missing = [x for x in missing if not x.startswith('embed_tokens.')]
        if disallowed_missing or unexpected:
            print('[SemEnc-S3] non-strict encoder load: missing=%s unexpected=%s' % (missing, unexpected))
        print('[SemEnc-S3] loaded pretrained T5 encoder blocks from %s' % ckpt_path)



        if self._semantic_stage_enabled():
            self._build_semantic_input_modules(checkpoint, ckpt_path)

    def _resolve_stage1_asset_path(self, path_value, ckpt_path, label):

        if path_value in (None, '', 'null', 'none'):
            raise FileNotFoundError('Stage-2 semantic input requires %s saved by Stage 1, got empty value' % label)
        raw = Path(str(path_value)).expanduser()
        candidates = []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.append(Path.cwd() / raw)
        ckpt_parent = Path(str(ckpt_path)).expanduser().resolve().parent
        candidates.append(ckpt_parent / raw.name)
        sem_dir = self.config.get('semantic_encoder_pretrain_dir')
        if sem_dir not in (None, '', 'null', 'none'):
            candidates.append(Path(str(sem_dir)).expanduser() / raw.name)
        for root_key in ('old_s3_root', 'OLD_S3_ROOT', 's3_root'):
            root = self.config.get(root_key)
            if root not in (None, '', 'null', 'none'):
                candidates.append(Path(str(root)).expanduser() / raw)
        seen = []
        for c in candidates:
            try:
                c = c.resolve()
            except Exception:
                c = Path(str(c))
            if str(c) in seen:
                continue
            seen.append(str(c))
            if c.exists():
                print('[S1Emb-LN-NEW] resolved Stage-1 %s: checkpoint_value=%s -> %s' % (label, path_value, c))
                return c
        raise FileNotFoundError(
            'Stage-2 semantic input requires %s saved by Stage 1: %s. Tried: %s'
            % (label, path_value, seen)
        )

    def _build_semantic_input_modules(self, checkpoint, ckpt_path):
        pca_file = self._resolve_stage1_asset_path(checkpoint.get('pca_embedding_file'), ckpt_path, 'pca_embedding_file')
        pca_embeddings = np.load(str(pca_file)).astype('float32')
        raw = torch.tensor(pca_embeddings, dtype=torch.float32)
        self.register_buffer('semenc_item_pca_embeddings', raw, persistent=False)
        item_ids = [int(x) for x in checkpoint.get('item_ids', [])]
        if len(item_ids) != raw.shape[0]:
            raise ValueError('semantic checkpoint item_ids length does not match pca embeddings: %d vs %d' % (len(item_ids), raw.shape[0]))
        max_item_id = max(item_ids) if item_ids else -1
        id_to_row = torch.full((max_item_id + 1,), -1, dtype=torch.long)
        for row, item_id in enumerate(item_ids):
            id_to_row[int(item_id)] = int(row)
        self.register_buffer('semenc_item_id_to_row', id_to_row, persistent=False)
        hidden = checkpoint.get('semantic_mlp_hidden_sizes') or self.config.get('semantic_mlp_hidden_sizes', [2048, 1024, 512, 256, int(self.config['d_model'])])
        self.semantic_mlp = SemanticProjectionMLP(raw.shape[1], hidden, float(self.config.get('semantic_mlp_dropout', 0.0)))
        if 'semantic_mlp_state' not in checkpoint:
            raise KeyError('semantic encoder checkpoint has no semantic_mlp_state: %s' % ckpt_path)
        self.semantic_mlp.load_state_dict(checkpoint['semantic_mlp_state'])
        d_model = int(self.config['d_model'])
        self.semenc_user_embedding = nn.Parameter(torch.zeros(d_model))
        self.semenc_eos_embedding = nn.Parameter(torch.zeros(d_model))
        with torch.no_grad():
            if 'user_embedding' in checkpoint:
                self.semenc_user_embedding.copy_(checkpoint['user_embedding'].view(-1))
            else:
                nn.init.normal_(self.semenc_user_embedding, std=0.02)
            if 'eos_embedding' in checkpoint:
                self.semenc_eos_embedding.copy_(checkpoint['eos_embedding'].view(-1))
            else:
                nn.init.normal_(self.semenc_eos_embedding, std=0.02)
        print('[SemEnc-S3] loaded semantic MLP/PCA item embeddings for frozen semantic-input decoder pretraining')

    def _freeze_t5_encoder_if_requested(self):
        if not bool(self.config.get('freeze_t5_encoder', False)):
            return
        frozen = 0
        for name, param in self.t5.encoder.named_parameters():



            if name.startswith('embed_tokens.'):
                continue
            param.requires_grad = False
            frozen += param.numel()
        if self._semantic_stage_enabled():
            for module in [self.semantic_mlp]:
                if module is not None:
                    for param in module.parameters():
                        param.requires_grad = False
            for param in [self.semenc_user_embedding, self.semenc_eos_embedding]:
                if param is not None:
                    param.requires_grad = False
        print('[SemEnc-S3] frozen T5 encoder block parameters: %d' % frozen)

    def _freeze_t5_decoder_if_requested(self):
        if not bool(self.config.get('freeze_t5_decoder', False)):
            return
        frozen = 0
        for param in self.t5.decoder.parameters():
            if param.requires_grad:
                frozen += param.numel()
            param.requires_grad = False
        if hasattr(self.t5, 'lm_head'):
            for param in self.t5.lm_head.parameters():
                if param.requires_grad:
                    frozen += param.numel()
                param.requires_grad = False


        if bool(self.config.get('separate_encoder_decoder_embeddings', True)) and hasattr(self.t5, 'shared'):
            for param in self.t5.shared.parameters():
                param.requires_grad = False
            if hasattr(self.t5.encoder, 'embed_tokens'):
                self.t5.encoder.embed_tokens.weight.requires_grad = True
        else:
            print('[SemEnc-S3][WARN] decoder freezing with shared embeddings also freezes encoder token embeddings; set separate_encoder_decoder_embeddings=true')
        print('[SemEnc-S3] frozen T5 decoder/lm-head parameters: %d' % frozen)

    def _s1emb_ln_bridge_enabled(self):
        return self.s1emb_ln_encoder_bridge is not None and not self._semantic_stage_enabled()

    def _build_s1emb_ln_encoder_bridge_if_requested(self):
        if not bool(self.config.get('use_s1emb_ln_encoder_bridge', False)):
            return
        if self._semantic_stage_enabled():
            print('[S1Emb-LN] requested but disabled for semantic-input GE-stage encoder path')
            return
        item_embedding_file = self.config.get('s1emb_item_embedding_file')
        self.s1emb_ln_encoder_bridge = S1EmbLNEncoderBridge(item_embedding_file, int(self.config['d_model']))
        rows, dim = self.s1emb_ln_encoder_bridge.item_embedding_matrix.shape
        print('[S1Emb-LN] ATTACHED in model.py: encoder input = LayerNorm(Emb(SIDToken)+ItemEmb); file=%s shape=(%d,%d) trainable_ln_params=%d' % (
            self.s1emb_ln_encoder_bridge.item_embedding_file,
            int(rows),
            int(dim),
            int(self.s1emb_ln_encoder_bridge.trainable_parameter_count),
        ))

    def s1emb_ln_status(self):
        if self.s1emb_ln_encoder_bridge is None:
            return '[S1Emb-LN][STATUS] active=False'
        rows, dim = self.s1emb_ln_encoder_bridge.item_embedding_matrix.shape
        return '[S1Emb-LN][STATUS] active=True file=%s shape=(%d,%d) trainable_ln_params=%d' % (
            self.s1emb_ln_encoder_bridge.item_embedding_file,
            int(rows),
            int(dim),
            int(self.s1emb_ln_encoder_bridge.trainable_parameter_count),
        )

    @property
    def n_parameters(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embedding = 0
        s1emb_ln = 0
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            if 'embed_tokens' in lname or 'embedding' in lname:
                embedding += param.numel()
            if name.startswith('s1emb_ln_encoder_bridge.'):
                s1emb_ln += param.numel()
        return '#Embedding parameters: %d\n#S1Emb-LN parameters: %d\n#Non-embedding parameters: %d\n#Total trainable parameters: %d' % (
            embedding, s1emb_ln, total - embedding, total
        )

    def _task_weights(self, batch, labels):
        if 'task_type' not in batch:
            return torch.ones(labels.shape[0], device=labels.device, dtype=torch.float32)
        task_type = batch['task_type'].to(labels.device).long()
        weights = torch.ones(labels.shape[0], device=labels.device, dtype=torch.float32)
        stage = str(self.config.get('rlp_train_stage', 'single_stage')).lower()
        if stage in {'relation_pretrain', 'onehop_pretrain'} and bool(self.config.get('relation_pretrain_unweighted', True)):
            return weights
        weights = torch.where(
            task_type.eq(1),
            torch.full_like(weights, float(self.config.get('lambda_onehop', 0.1))),
            weights,
        )
        return weights

    def _semantic_encoder_inputs(self, batch):
        if self.semantic_mlp is None or self.semenc_item_pca_embeddings is None or self.semenc_item_id_to_row is None:
            raise RuntimeError('Semantic encoder inputs requested but semantic modules are not initialized')
        item_ids = batch['semantic_history_items'].to(self.semenc_item_pca_embeddings.device).long()
        hist_mask = batch['semantic_history_mask'].to(self.semenc_item_pca_embeddings.device).long()
        valid_ids = item_ids.ge(0)
        clipped = item_ids.clamp_min(0)
        if clipped.numel() and int(clipped.max().detach().cpu()) >= self.semenc_item_id_to_row.numel():
            raise KeyError('semantic_history_items contains item id outside Stage-1 item catalog')
        rows = self.semenc_item_id_to_row.index_select(0, clipped.view(-1)).view_as(item_ids)
        rows = torch.where(valid_ids, rows, torch.zeros_like(rows))
        if torch.any((rows < 0) & valid_ids):
            bad = item_ids[((rows < 0) & valid_ids)][0].item()
            raise KeyError('history item %d is absent from Stage-1 semantic encoder item catalog' % bad)
        item_vecs = self.semantic_mlp(self.semenc_item_pca_embeddings)
        hist_emb = item_vecs.index_select(0, rows.view(-1)).view(item_ids.shape[0], item_ids.shape[1], -1)
        hist_emb = hist_emb * hist_mask[:, :, None].float()
        B = item_ids.shape[0]
        user = self.semenc_user_embedding.view(1, 1, -1).expand(B, 1, -1)
        eos = self.semenc_eos_embedding.view(1, 1, -1).expand(B, 1, -1)
        inputs = torch.cat([user, hist_emb, eos], dim=1)
        attention_mask = torch.cat([
            torch.ones(B, 1, dtype=torch.long, device=item_ids.device),
            hist_mask.long(),
            torch.ones(B, 1, dtype=torch.long, device=item_ids.device),
        ], dim=1)
        return inputs, attention_mask

    def _encode(self, batch):
        if self._semantic_stage_enabled():
            inputs_embeds, attention_mask = self._semantic_encoder_inputs(batch)
            hidden = self.t5.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            ).last_hidden_state
            return hidden, attention_mask
        if self._s1emb_ln_bridge_enabled():
            inputs_embeds = self.s1emb_ln_encoder_bridge(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                s1emb_input_item_ids=batch.get('s1emb_input_item_ids'),
                encoder_embed_tokens=self.t5.encoder.embed_tokens,
            )
            hidden = self.t5.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=batch['attention_mask'],
                return_dict=True,
            ).last_hidden_state
            return hidden, batch['attention_mask']
        hidden = self.t5.encoder(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            return_dict=True,
        ).last_hidden_state
        return hidden, batch['attention_mask']

    def forward(self, batch):
        labels = batch['labels']
        decoder_input_ids = batch.get('decoder_input_ids')
        if decoder_input_ids is None:
            decoder_input_ids = self.t5._shift_right(labels)
        if self._semantic_stage_enabled() or self._s1emb_ln_bridge_enabled():
            encoder_hidden, encoder_mask = self._encode(batch)
            outputs = self.t5(
                encoder_outputs=BaseModelOutput(last_hidden_state=encoder_hidden),
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
                return_dict=True,
            )
        else:
            outputs = self.t5(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
                return_dict=True,
            )
        logits = outputs.logits / self.ranking_temperature
        flat_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction='none',
        ).view_as(labels).float()
        valid = labels.ne(-100).float()
        sample_weights = self._task_weights(batch, labels)[:, None]
        denom = (valid * sample_weights).sum().clamp_min(1.0)
        loss = (flat_loss * valid * sample_weights).sum() / denom
        return SimpleNamespace(loss=loss, logits=outputs.logits)

    def _lm_logits(self, hidden):
        if self.t5.config.tie_word_embeddings:
            hidden = hidden * (self.t5.model_dim ** -0.5)
        return self.t5.lm_head(hidden)

    def _mask_logits(self, logits, decoder_input_ids, digit_index):
        if self.constraint_mode == 'none':
            return logits
        masked = torch.full_like(logits, torch.finfo(logits.dtype).min)
        if self.constraint_mode == 'digit':
            allowed = torch.tensor(
                self.tokenizer.allowed_digit_tokens(digit_index),
                device=logits.device,
                dtype=torch.long,
            )
            masked[:, allowed] = logits[:, allowed]
            return masked
        start = self.decoder_prefix_len
        for row in range(logits.shape[0]):
            prefix = decoder_input_ids[row, start:].tolist()
            allowed_values = self.tokenizer.allowed_next_tokens(prefix)
            if not allowed_values:
                allowed_values = self.tokenizer.allowed_digit_tokens(digit_index)
            allowed = torch.tensor(allowed_values, device=logits.device, dtype=torch.long)
            masked[row, allowed] = logits[row, allowed]
        return masked

    def _initial_decoder_ids(self, batch_size, device):

        start_token_id = self.t5.config.decoder_start_token_id
        if start_token_id is None:
            start_token_id = self.tokenizer.padding_token
        if start_token_id is None:
            raise ValueError('decoder_start_token_id and tokenizer.padding_token are both None')
        return torch.full(
            (int(batch_size), 1),
            int(start_token_id),
            dtype=torch.long,
            device=device,
        )

    @torch.no_grad()
    def _custom_beam_search(self, batch, n_return_sequences):
        batch_size = batch['input_ids'].shape[0]
        num_beams = int(self.config.get('test_num_beams', self.config['num_beams']))
        if n_return_sequences > num_beams:
            raise ValueError('n_return_sequences cannot exceed num_beams')
        encoder, encoder_mask = self._encode(batch)
        encoder = encoder.repeat_interleave(num_beams, dim=0)
        expanded_mask = encoder_mask.repeat_interleave(num_beams, dim=0)
        decoder_ids = self._initial_decoder_ids(batch_size * num_beams, encoder.device)
        beam_scores = torch.full(
            (batch_size, num_beams),
            -1.0e9,
            dtype=torch.float32,
            device=encoder.device,
        )
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.reshape(-1)
        for digit in range(self.tokenizer.n_digit):
            decoder = self.t5.decoder(
                input_ids=decoder_ids,
                encoder_hidden_states=encoder,
                encoder_attention_mask=expanded_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1, :]
            logits = self._lm_logits(decoder)
            logits = self._mask_logits(logits, decoder_ids, digit)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            scores = log_probs + beam_scores[:, None]
            scores = scores.view(batch_size, num_beams * logits.shape[-1])
            next_scores, next_indices = torch.topk(scores, k=num_beams, dim=-1)
            next_beam = torch.div(next_indices, logits.shape[-1], rounding_mode='floor')
            next_token = next_indices.remainder(logits.shape[-1])
            batch_offset = torch.arange(batch_size, device=encoder.device)[:, None] * num_beams
            gather = (next_beam + batch_offset).reshape(-1)
            decoder_ids = torch.cat([
                decoder_ids.index_select(0, gather),
                next_token.reshape(-1, 1),
            ], dim=1)
            encoder = encoder.index_select(0, gather)
            expanded_mask = expanded_mask.index_select(0, gather)
            beam_scores = next_scores.reshape(-1)
        start = self.decoder_prefix_len
        sequences = decoder_ids[:, start:start + self.tokenizer.n_digit].view(
            batch_size, num_beams, self.tokenizer.n_digit
        )
        scores = beam_scores.view(batch_size, num_beams)
        return sequences[:, :n_return_sequences].contiguous(), scores[:, :n_return_sequences].contiguous()

    def _hf_prefix_allowed_tokens(self, batch_id, input_ids):
        del batch_id
        generated = input_ids.tolist()
        start = self.decoder_prefix_len
        sid_prefix = generated[start:]
        if len(sid_prefix) >= self.tokenizer.n_digit:
            return [self.tokenizer.eos_token]
        if self.constraint_mode == 'digit':
            return list(self.tokenizer.allowed_digit_tokens(len(sid_prefix)))
        allowed = self.tokenizer.allowed_next_tokens(sid_prefix)
        if not allowed:
            allowed = self.tokenizer.allowed_digit_tokens(len(sid_prefix))
        return list(allowed)

    @torch.no_grad()
    def _hf_generate(self, batch, n_return_sequences):
        num_beams = int(self.config.get('test_num_beams', self.config['num_beams']))
        prefix_fn = self._hf_prefix_allowed_tokens if self.constraint_mode in {'trie', 'digit'} else None
        decoder_input_ids = self._initial_decoder_ids(batch['input_ids'].shape[0], batch['input_ids'].device)
        if self._semantic_stage_enabled():
            encoder_hidden, encoder_mask = self._encode(batch)
            outputs = self.t5.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=encoder_hidden),
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input_ids,
                num_beams=num_beams,
                num_return_sequences=n_return_sequences,
                max_new_tokens=self.tokenizer.n_digit + 1,
                min_new_tokens=self.tokenizer.n_digit + 1,
                early_stopping=True,
                prefix_allowed_tokens_fn=prefix_fn,
                return_dict_in_generate=True,
                output_scores=True,
            )
        else:
            outputs = self.t5.generate(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                decoder_input_ids=decoder_input_ids,
                num_beams=num_beams,
                num_return_sequences=n_return_sequences,
                max_new_tokens=self.tokenizer.n_digit + 1,
                min_new_tokens=self.tokenizer.n_digit + 1,
                early_stopping=True,
                prefix_allowed_tokens_fn=prefix_fn,
                return_dict_in_generate=True,
                output_scores=True,
            )
        start = self.decoder_prefix_len
        sequences = outputs.sequences[:, start:start + self.tokenizer.n_digit]
        sequences = sequences.view(batch['input_ids'].shape[0], n_return_sequences, self.tokenizer.n_digit)
        scores = outputs.sequences_scores.view(batch['input_ids'].shape[0], n_return_sequences)
        return sequences.contiguous(), scores.contiguous()

    @torch.no_grad()
    def generate(self, batch, n_return_sequences):
        if self.generation_backend == 'hf':
            return self._hf_generate(batch, n_return_sequences)
        return self._custom_beam_search(batch, n_return_sequences)
