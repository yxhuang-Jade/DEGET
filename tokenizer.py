import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch


class Tokenizer:
    def __init__(self, config):
        self.config = config
        with open(config['sid_file'], 'r', encoding='utf-8') as handle:
            data = json.load(handle)

        self.n_codebook = [int(x) for x in data.get('codebook_size', config['codebook_size'])]
        self.n_digit = int(data.get('n_codebooks', config['n_codebooks']))
        if self.n_digit != 4 or self.n_codebook != [256, 256, 256, 256]:
            raise ValueError('TIGER/DEGET requires four codebooks [256,256,256,256], got %r/%d' % (self.n_codebook, self.n_digit))
        config['codebook_size'] = list(self.n_codebook)
        config['n_codebooks'] = self.n_digit

        self.collision_assignment_mode = str(data.get('collision_assignment_mode', config.get('collision_assignment_mode', 'pctx_one_based'))).lower()
        self.offset = [0, 256, 512, 768]
        raw_mapping = {int(k): [int(x) for x in v] for k, v in data['item2tokens'].items()}
        self._validate_collision_assignment(raw_mapping)

        self.item2tokens = {}
        self.tokens2item = {}
        for item_id, raw_codes in sorted(raw_mapping.items()):
            tokens = []
            for digit, code in enumerate(raw_codes):
                if not 0 <= code < 256:
                    raise ValueError('Item %d code %d out of range at digit %d' % (item_id, code, digit))
                tokens.append(code + self.offset[digit] + 1)
            key = tuple(tokens)
            if key in self.tokens2item:
                raise ValueError('Duplicated complete SID: %s' % (key,))
            self.item2tokens[item_id] = key
            self.tokens2item[key] = item_id

        self.padding_token = 0
        self.base_user_token = sum(self.n_codebook) + 1
        self.n_user_tokens = int(config.get('n_user_tokens', 1))
        if self.n_user_tokens < 1:
            raise ValueError('n_user_tokens must be positive')
        self.user_token_mode = str(config.get('user_token_mode', 'hash')).lower()
        if self.user_token_mode not in {'shared', 'hash'}:
            raise ValueError('user_token_mode must be shared or hash')
        self.eos_token = self.base_user_token + self.n_user_tokens

        self.use_task_tokens = bool(config.get('use_task_tokens', True))
        cursor = self.eos_token + 1
        self.next_task_token = None
        self.onehop_task_token = None
        self.special_token_ids = []
        if self.use_task_tokens:
            self.next_task_token = cursor
            self.special_token_ids.append(cursor)
            cursor += 1
            self.onehop_task_token = cursor
            self.special_token_ids.append(cursor)
            cursor += 1
        self._vocab_size = cursor
        self.task_name_to_token = {'next': self.next_task_token, 'onehop': self.onehop_task_token}
        self.task_name_to_id = {'next': 0, 'onehop': 1}

        semantic_name = data.get('semantic_vector_file') or data.get('semantic_vectors_file')
        self.semantic_vector_file = None
        if semantic_name not in (None, '', 'null', 'none'):
            semantic_path = Path(str(semantic_name))
            if not semantic_path.is_absolute():
                semantic_path = Path(str(config['sid_file'])).parent / semantic_path
            self.semantic_vector_file = str(semantic_path)
            config['semantic_vector_file'] = str(semantic_path)

        canonical = json.dumps({str(k): list(v) for k, v in sorted(self.item2tokens.items())}, sort_keys=True, separators=(',', ':'))
        self.sid_fingerprint = str(data.get('mapping_fingerprint') or hashlib.sha256(canonical.encode('utf-8')).hexdigest())
        self.prefix_to_next = self._build_trie()
        self._validate_interaction_catalog_if_available()

    def _validate_interaction_catalog_if_available(self):
        data_dir, dataset = self.config.get('data_dir'), self.config.get('dataset')
        if not data_dir or not dataset:
            return
        path = Path(str(data_dir)) / ('%s.inter.json' % dataset)
        if not path.exists():
            return
        with open(path, 'r', encoding='utf-8') as handle:
            interactions = json.load(handle)
        interacted = {int(item) for sequence in interactions.values() for item in sequence}
        missing = sorted(interacted.difference(self.item2tokens))
        if missing:
            raise ValueError('SID mapping misses %d interacted items; first IDs: %s' % (len(missing), missing[:10]))

    def _validate_collision_assignment(self, mapping):
        groups = defaultdict(list)
        for item_id, codes in mapping.items():
            if len(codes) != 4:
                raise ValueError('Item %d SID must contain four codes' % item_id)
            groups[tuple(codes[:3])].append((item_id, codes[3]))
        start = 0 if self.collision_assignment_mode in {'tiger_zero_based', 'zero_based'} else 1
        for prefix, rows in groups.items():
            expected = [(item_id, rank) for rank, item_id in enumerate(sorted(x[0] for x in rows), start=start)]
            actual = sorted(rows)
            if actual != expected:
                raise ValueError('Collision digit mismatch mode=%s prefix=%s expected=%s got=%s' % (
                    self.collision_assignment_mode, prefix, expected, actual))

    def _build_trie(self):
        mapping = defaultdict(set)
        for sid in self.item2tokens.values():
            for depth in range(self.n_digit):
                mapping[tuple(sid[:depth])].add(int(sid[depth]))
            mapping[tuple(sid)].add(self.eos_token)
        return {key: tuple(sorted(value)) for key, value in mapping.items()}

    @property
    def vocab_size(self):
        return self._vocab_size

    @property
    def decoder_prefix_len(self):
        return 1

    @property
    def max_token_seq_len(self):
        extra = 1  
        if bool(self.config.get('rlp_keep_user_token_for_next', True)):
            extra += 1
        if self.use_task_tokens:
            extra += 1
        return int(self.config['max_item_seq_len']) * self.n_digit + extra

    @property
    def max_relation_seq_len(self):
        return self.n_digit + 2

    def _user_token(self, user_id):
        if self.user_token_mode == 'hash':
            return self.base_user_token + (int(user_id) % self.n_user_tokens)
        return self.base_user_token

    def _pad(self, ids):
        mask = [1] * len(ids)
        padding = self.max_token_seq_len - len(ids)
        if padding < 0:
            raise RuntimeError('Encoded sequence exceeds max_token_seq_len: %d > %d' % (len(ids), self.max_token_seq_len))
        return torch.tensor(list(ids) + [self.padding_token] * padding, dtype=torch.long), torch.tensor(mask + [0] * padding, dtype=torch.long)

    def _pad_item_ids(self, item_ids):
        padding = self.max_token_seq_len - len(item_ids)
        if padding < 0:
            raise RuntimeError('S1Emb item-id sequence exceeds max_token_seq_len')
        return torch.tensor(list(item_ids) + [-1] * padding, dtype=torch.long)

    def encode_history(self, user_id, sequence):
        sequence = [int(x) for x in sequence][-int(self.config['max_item_seq_len']):]
        ids, s1emb_item_ids = [], []
        if self.use_task_tokens:
            ids.append(self.next_task_token); s1emb_item_ids.append(-1)
        if bool(self.config.get('rlp_keep_user_token_for_next', True)):
            ids.append(self._user_token(user_id)); s1emb_item_ids.append(-1)
        for item_id in sequence:
            if item_id not in self.item2tokens:
                raise KeyError('History item %d is absent from SID mapping' % item_id)
            tokens = list(self.item2tokens[item_id])
            ids.extend(tokens); s1emb_item_ids.extend([item_id] * len(tokens))
        ids.append(self.eos_token); s1emb_item_ids.append(-1)
        input_ids, attention_mask = self._pad(ids)
        return input_ids, attention_mask, self._pad_item_ids(s1emb_item_ids)

    def build_semantic_history_fields(self, sequence):
        max_len = int(self.config['max_item_seq_len'])
        sequence = [int(x) for x in sequence][-max_len:]
        return torch.tensor(sequence + [-1] * (max_len-len(sequence)), dtype=torch.long), torch.tensor([1]*len(sequence)+[0]*(max_len-len(sequence)), dtype=torch.long)

    def encode_relation_source(self, task, source_item):
        if not self.use_task_tokens:
            raise RuntimeError('Relation samples require use_task_tokens=true')
        source_item = int(source_item)
        tokens = list(self.item2tokens[source_item])
        ids = [self.task_name_to_token[str(task)]] + tokens + [self.eos_token]
        item_ids = [-1] + [source_item] * len(tokens) + [-1]
        input_ids, attention_mask = self._pad(ids)
        return input_ids, attention_mask, self._pad_item_ids(item_ids)

    def build_decoder_fields(self, target):
        target = int(target)
        target_sid = list(self.item2tokens[target])
        decoder_input_ids = [self.padding_token] + target_sid
        labels = target_sid + [self.eos_token]
        return torch.tensor(decoder_input_ids), torch.tensor(labels), torch.tensor(target_sid)

    def tokenize(self, example):
        task = str(example.get('task', 'next'))
        if task == 'next':
            history_seq = list(example['item_seq'])
            input_ids, attention_mask, s1emb_input_item_ids = self.encode_history(example['user'], history_seq)
        elif task == 'onehop':
            history_seq = [int(example['source_item'])]
            input_ids, attention_mask, s1emb_input_item_ids = self.encode_relation_source(task, example['source_item'])
        else:
            raise ValueError('Unknown task: %s' % task)
        semantic_history_items, semantic_history_mask = self.build_semantic_history_fields(history_seq)
        decoder_input_ids, labels, target_tokens = self.build_decoder_fields(example['target'])
        return {
            'input_ids': input_ids, 'attention_mask': attention_mask,
            's1emb_input_item_ids': s1emb_input_item_ids,
            'semantic_history_items': semantic_history_items,
            'semantic_history_mask': semantic_history_mask,
            'decoder_input_ids': decoder_input_ids, 'labels': labels,
            'target_tokens': target_tokens,
            'target_item_id': torch.tensor(int(example['target']), dtype=torch.long),
            'task_type': torch.tensor(self.task_name_to_id[task], dtype=torch.long),
        }

    def allowed_digit_tokens(self, digit_index):
        if 0 <= int(digit_index) < self.n_digit:
            start = self.offset[int(digit_index)] + 1
            return tuple(range(start, start + 256))
        return (self.eos_token,)

    def allowed_next_tokens(self, generated_prefix):
        return self.prefix_to_next.get(tuple(int(x) for x in generated_prefix), tuple())

    def decode_item(self, tokens):
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().tolist()
        return self.tokens2item.get(tuple(int(x) for x in tokens[:self.n_digit]))
