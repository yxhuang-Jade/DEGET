import argparse
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from collator import TIGERCollator
from data_utils import prepare_data
from dataset import SeqRecDataset
from evaluator import Evaluator
from model import TIGER
from tokenizer import Tokenizer
from prepare_sids import default_sid_path, prepare_sid_assets, resolve_existing_sid_assets
from utils import apply_environment_overrides, apply_overrides, load_config, resolve_checkpoint, safe_torch_load, set_seed, setup_logging



def _ensure_existing_sid_for_test(config, checkpoint):
    sid_file = resolve_existing_sid_assets(config, checkpoint=checkpoint)
    if sid_file:
        config['sid_file'] = sid_file
        return config
    if bool(config.get('allow_auto_sid_build_in_test', False)):
        sid_file, config = prepare_sid_assets(config, force=False)
        config['sid_file'] = sid_file
        return config
    raise RuntimeError(
        'SID file is missing for this checkpoint, and test.py is not allowed to rebuild RQ-VAE. '
        'Use the exact SID file saved in the training checkpoint or pass `--sid_file=/xxx/items.sid.json`. '
        'Expected checkpoint SID fingerprint: %s' % (checkpoint.get('sid_fingerprint') if isinstance(checkpoint, dict) else None)
    )


def normalize_test_rlp_config(config):

    stage = str(config.get('rlp_train_stage', 'next_finetune')).lower()
    if stage in {'semantic_decoder_pretrain', 's2_semantic_decoder_pretrain'}:
        config['rlp_train_stage'] = 'semantic_decoder_pretrain'
        config['use_semantic_encoder_inputs'] = True
        config['freeze_t5_encoder'] = True
        config['freeze_t5_decoder'] = False
    elif stage in {'sid_encoder_adapt', 's3_sid_encoder_adapt'}:
        config['rlp_train_stage'] = 'sid_encoder_adapt'
        config['use_semantic_encoder_inputs'] = False
        config['freeze_t5_encoder'] = False
        config['freeze_t5_decoder'] = True
        config['separate_encoder_decoder_embeddings'] = True
    elif stage == 'single_stage':
        config['rlp_train_stage'] = 'single_stage'
    else:
        config['rlp_train_stage'] = 'next_finetune'
        config['use_semantic_encoder_inputs'] = False
        config['freeze_t5_encoder'] = False
        config['freeze_t5_decoder'] = False
    config['relation_multitask'] = False
    config['relation_next_ratio'] = 1.0
    config['relation_onehop_ratio'] = 0.0
    config['lambda_onehop'] = 0.0
    return config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', default='config_TIGER.yaml')
    parser.add_argument('--sid_file', default=None)
    parser.add_argument('--ckpt_path', required=True)
    args, unknown = parser.parse_known_args()
    config = apply_environment_overrides(load_config(args.config_file))
    config = apply_overrides(config, unknown)
    config = normalize_test_rlp_config(config)
    if args.sid_file:
        config['sid_file'] = args.sid_file
    checkpoint_path = resolve_checkpoint(args.ckpt_path)
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')
    config = prepare_data(config)
    config = _ensure_existing_sid_for_test(config, checkpoint if isinstance(checkpoint, dict) else {})
    set_seed(config.get('rand_seed', 2024), bool(config.get('reproducibility', True)))
    _, logger = setup_logging(config['log_dir'], config['model_name'] + '_test')
    logger.info('Using existing SID file without rebuilding RQ-VAE: %s', config['sid_file'])
    tokenizer = Tokenizer(config)
    model = TIGER(config, tokenizer)
    if hasattr(model, 's1emb_ln_status'):
        logger.info(model.s1emb_ln_status())
    expected_sid = checkpoint.get('sid_fingerprint') if isinstance(checkpoint, dict) else None
    if expected_sid is not None and str(expected_sid) != str(tokenizer.sid_fingerprint):
        raise ValueError(
            'Checkpoint SID fingerprint does not match the active SID mapping: %s != %s'
            % (expected_sid, tokenizer.sid_fingerprint)
        )
    model.load_state_dict(checkpoint.get('model_state', checkpoint), strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    dataset = SeqRecDataset(config, 'test')
    loader = DataLoader(dataset, batch_size=int(config.get('test_batch_size', config['eval_batch_size'])), shuffle=False, collate_fn=TIGERCollator(tokenizer), num_workers=int(config.get('num_proc', 0)))
    evaluator = Evaluator(config, tokenizer)
    collected = defaultdict(list)
    with torch.no_grad():
        for batch in tqdm(loader, desc='Test'):
            batch = {key: value.to(device) for key, value in batch.items()}
            predictions, _ = model.generate(batch, evaluator.maxk)
            values = evaluator.batch_metrics(predictions, batch.get('target_tokens', batch['labels']))
            for key, tensor in values.items():
                collected[key].append(tensor.cpu())
    metrics = evaluator.reduce(collected)
    logger.info('Test: %s', metrics)
    Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(config['results_dir'], 'test_results.json'), 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2)


if __name__ == '__main__':
    main()
