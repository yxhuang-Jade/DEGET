import json
import os
import random
from collections import Counter
from pathlib import Path

from torch.utils.data import Dataset


def _load_interactions(config):
    path = os.path.join(config['data_dir'], '%s.inter.json' % config['dataset'])
    with open(path, 'r', encoding='utf-8') as handle:
        interactions = json.load(handle)
    return {int(user): [int(x) for x in seq] for user, seq in interactions.items()}


def _base_next_samples(config, split):
    interactions = _load_interactions(config)
    samples = []
    max_len = int(config['max_item_seq_len'])
    for user, sequence in interactions.items():
        if len(sequence) < 3:
            continue
        if split == 'train':


            train_sequence = sequence[:-2]
            for index in range(1, len(train_sequence)):
                samples.append({
                    'task': 'next',
                    'user': user,
                    'item_seq': train_sequence[:index][-max_len:],
                    'target': train_sequence[index],
                })
        elif split == 'valid':
            samples.append({
                'task': 'next',
                'user': user,
                'item_seq': sequence[:-2][-max_len:],
                'target': sequence[-2],
            })
        elif split == 'test':
            samples.append({
                'task': 'next',
                'user': user,
                'item_seq': sequence[:-1][-max_len:],
                'target': sequence[-1],
            })
        else:
            raise ValueError('Unknown split: %s' % split)
    return samples


def _item_catalog(config):
    path = os.path.join(config['data_dir'], '%s.item.json' % config['dataset'])
    with open(path, 'r', encoding='utf-8') as handle:
        item_metadata = json.load(handle)
    return {int(x) for x in item_metadata.keys()}


def _onehop_cache_path(config):
    explicit = config.get('onehop_cache_file') or config.get('relation_cache_file')
    if explicit not in (None, '', 'null', 'none'):
        return Path(str(explicit))
    sid_file = config.get('sid_file')
    if sid_file:
        return Path(str(sid_file)).parent / 'rlp_onehop_transitions.json'
    return Path(str(config.get('sid_cache_dir', './sid_cache_tiger2014_rlp_onehop'))) / str(config['dataset']) / 'rlp_onehop_transitions.json'


def build_or_load_onehop_transitions(config, item_catalog=None):

    if item_catalog is None:
        item_catalog = _item_catalog(config)
    path = _onehop_cache_path(config)
    if path.exists() and not bool(config.get('force_rebuild_onehop_cache', False)):
        with open(path, 'r', encoding='utf-8') as handle:
            return json.load(handle)

    interactions = _load_interactions(config)
    pairs = []
    counter = Counter()
    skipped = 0
    for user, sequence in interactions.items():
        del user
        mode = str(config.get('onehop_sequence_mode', 'full_inter_sequence')).lower()
        if mode in {'full_inter_sequence', 'full', 'all'}:
            source_sequence = sequence
        elif mode in {'tiger_train_prefix', 'train_prefix', 'sequence_minus_two'}:
            source_sequence = sequence[:-2]
        else:
            raise ValueError('Unknown onehop_sequence_mode: %s' % mode)
        train_sequence = [int(x) for x in source_sequence if int(x) in item_catalog]
        if len(train_sequence) < 2:
            continue
        for source, target in zip(train_sequence[:-1], train_sequence[1:]):
            source = int(source)
            target = int(target)
            if source == target and not bool(config.get('onehop_keep_self_transition', True)):
                skipped += 1
                continue
            pairs.append([source, target])
            counter[(source, target)] += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'onehop_pairs': pairs,
        'meta': {
            'dataset': str(config.get('dataset')),
            'num_pairs': len(pairs),
            'num_unique_pairs': len(counter),
            'skipped_self_pairs': int(skipped),
            'onehop_sequence_mode': str(config.get('onehop_sequence_mode', 'full_inter_sequence')),
            'definition': 'For each Stage-1 training sequence, add every adjacent transition i_t -> i_{t+1}. Duplicates are preserved.',
            'example': '[1,5,9,8,4] -> [1,5], [5,9], [9,8], [8,4]',
        },
    }
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


def _onehop_samples(config, item_catalog=None):
    if item_catalog is None:
        item_catalog = _item_catalog(config)
    payload = build_or_load_onehop_transitions(config, item_catalog)
    samples = []
    for source, target in payload.get('onehop_pairs', []):
        source = int(source)
        target = int(target)
        if source in item_catalog and target in item_catalog:
            samples.append({
                'task': 'onehop',
                'user': 0,
                'item_seq': [],
                'source_item': source,
                'target': target,
            })
    return samples


class SeqRecDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        self.stage = str(config.get('rlp_train_stage', 'single_stage')).lower()

        if split != 'train':


            self.samples = _base_next_samples(config, split)
        elif self.stage in {'relation_pretrain', 'onehop_pretrain'}:
            self.samples = self._onehop_pretrain_samples()
        elif self.stage in {'semantic_decoder_pretrain', 's2_semantic_decoder_pretrain'}:



            self.samples = _base_next_samples(config, split)
        elif self.stage in {'sid_encoder_adapt', 's3_sid_encoder_adapt'}:


            self.samples = _base_next_samples(config, split)
        elif self.stage == 'next_finetune':
            self.samples = _base_next_samples(config, split)
            if bool(config.get('stage2_keep_onehop_multitask', False)):
                self.samples = self._mix_onehop_samples(self.samples)
        elif self.stage in {'single_stage', 'multitask'}:
            self.samples = _base_next_samples(config, split)
            if bool(config.get('relation_multitask', False)):
                self.samples = self._mix_onehop_samples(self.samples)
        else:
            raise ValueError('Unknown rlp_train_stage: %s' % self.stage)

        print('%s dataset size: %d' % (split, len(self.samples)))

    def _onehop_pretrain_samples(self):
        rng = random.Random(int(self.config.get('rand_seed', 2024)))
        item_catalog = _item_catalog(self.config)
        samples = _onehop_samples(self.config, item_catalog)
        rng.shuffle(samples)
        if not samples:
            raise RuntimeError('No one-hop transition samples were built for relation_pretrain stage')
        return samples

    def _mix_onehop_samples(self, next_samples):
        if not next_samples:
            return []
        rng = random.Random(int(self.config.get('rand_seed', 2024)))
        item_catalog = _item_catalog(self.config)
        onehop_pool = _onehop_samples(self.config, item_catalog)
        if not onehop_pool:
            return list(next_samples)
        next_ratio = float(self.config.get('relation_next_ratio', 1.0))
        onehop_ratio = float(self.config.get('relation_onehop_ratio', 0.0))
        next_count = len(next_samples)
        if next_ratio <= 0.0 or onehop_ratio <= 0.0:
            return list(next_samples)
        onehop_count = int(round(next_count * onehop_ratio / next_ratio))
        mixed = list(next_samples)
        mixed.extend(dict(rng.choice(onehop_pool)) for _ in range(onehop_count))
        rng.shuffle(mixed)
        return mixed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
