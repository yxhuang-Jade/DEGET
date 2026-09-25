import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from collator import TIGERCollator
from data_utils import prepare_data
from dataset import SeqRecDataset
from model import TIGER
from prepare_sids import prepare_sid_assets, resolve_existing_sid_assets
from tokenizer import Tokenizer
from trainer import Trainer
from utils import parse_common_args, set_seed, setup_logging, safe_torch_load, resolve_checkpoint


def load_initial_checkpoint_if_needed(model, config, logger):
    checkpoint_path = config.get('init_checkpoint') or config.get('stage1_checkpoint')
    if checkpoint_path in (None, '', 'null', 'none'):
        return
    checkpoint_path = resolve_checkpoint(str(checkpoint_path))
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict) and checkpoint.get('sid_fingerprint') is not None:
        expected_sid = str(checkpoint.get('sid_fingerprint'))
        active_sid = str(model.tokenizer.sid_fingerprint)
        if expected_sid != active_sid:
            raise ValueError(
                'Init checkpoint SID fingerprint does not match the active tokenizer: %s != %s. '
                'Do not rebuild SID between stages; pass the original --sid_file.'
                % (expected_sid, active_sid)
            )
    state = checkpoint.get('model_state', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(
            'Loaded initial checkpoint with non-strict matching: missing=%s unexpected=%s',
            missing,
            unexpected,
        )
    logger.info('Loaded initial checkpoint from %s', checkpoint_path)



def _load_checkpoint_for_sid_resolution(config, logger=None):
    checkpoint_path = config.get('init_checkpoint') or config.get('stage1_checkpoint')
    if checkpoint_path in (None, '', 'null', 'none'):
        return None
    try:
        resolved = resolve_checkpoint(str(checkpoint_path))
        checkpoint = safe_torch_load(resolved, map_location='cpu')
        return checkpoint if isinstance(checkpoint, dict) else None
    except Exception as exc:
        if logger is not None:
            logger.warning('Could not inspect init checkpoint for SID resolution: %s', exc)
        return None


def _ensure_existing_sid_for_training(config, logger=None):
    checkpoint = _load_checkpoint_for_sid_resolution(config, logger)
    sid_file = resolve_existing_sid_assets(config, checkpoint=checkpoint)
    if sid_file:
        config['sid_file'] = sid_file
        if logger is not None:
            logger.info('Using existing SID file without rebuilding RQ-VAE: %s', sid_file)
        return config
    if bool(config.get('allow_auto_sid_build_in_train', False)):
        sid_file, config = prepare_sid_assets(config, force=False)
        config['sid_file'] = sid_file
        if logger is not None:
            logger.info('Built SID file during training because allow_auto_sid_build_in_train=true: %s', sid_file)
        return config
    raise RuntimeError(
        'SID file is missing. This S3 pipeline must not rebuild RQ-VAE inside train.py. '
        'Run the documented SID preparation script for TIGER or DEGET, '
        'or pass the original SID file with `--sid_file=/xxx/items.sid.json`. '
        'This prevents Stage-2/Stage-3/Stage-4 from silently training or testing on a new SID mapping.'
    )


def normalize_staged_rlp_config(config, logger=None):

    stage = str(config.get('rlp_train_stage', 'next_finetune')).lower()
    config['rlp_train_stage'] = stage

    if stage in {'relation_pretrain', 'onehop_pretrain'}:

        config['relation_multitask'] = True
        config['relation_next_ratio'] = 0.0
        config['relation_onehop_ratio'] = 1.0
        if bool(config.get('relation_pretrain_unweighted', True)):
            config['lambda_onehop'] = 1.0
        config['stage2_keep_onehop_multitask'] = False
        config['epochs'] = int(config.get('relation_pretrain_epochs', config.get('epochs', 100)))
        config['patience'] = int(config.get('stage1_patience', config.get('patience', 10)))
        config['val_delay'] = int(config.get('stage1_val_delay', config.get('val_delay', 0)))
        config['eval_interval'] = int(config.get('stage1_eval_interval', config.get('eval_interval', 1)))
        config['relation_pretrain_eval_next'] = bool(config.get('relation_pretrain_eval_next', True))
        config['relation_pretrain_eval_test'] = bool(config.get('relation_pretrain_eval_test', False))
        config['freeze_t5_encoder'] = True
        config['freeze_t5_decoder'] = False
        config['load_semantic_encoder_to_tiger'] = True
        config['use_semantic_encoder_inputs'] = False
        if logger is not None:
            logger.info(
                'Legacy one-hop Stage 2 active: frozen encoder block + one-hop SID transition; '
                'epochs=%s patience=%s val_delay=%s eval_interval=%s.',
                config['epochs'], config['patience'], config['val_delay'], config['eval_interval']
            )
        return config

    if stage in {'semantic_decoder_pretrain', 's2_semantic_decoder_pretrain'}:



        config['relation_multitask'] = False
        config['relation_next_ratio'] = 1.0
        config['relation_onehop_ratio'] = 0.0
        config['lambda_onehop'] = 0.0
        config['stage2_keep_onehop_multitask'] = False
        config['epochs'] = int(config.get('semantic_decoder_pretrain_epochs', config.get('stage2_decoder_epochs', config.get('relation_pretrain_epochs', 100))))
        config['patience'] = int(config.get('semantic_decoder_pretrain_patience', config.get('stage1_patience', 10)))
        config['val_delay'] = int(config.get('semantic_decoder_pretrain_val_delay', config.get('stage1_val_delay', 10)))
        config['eval_interval'] = int(config.get('semantic_decoder_pretrain_eval_interval', config.get('stage1_eval_interval', 1)))
        config['relation_pretrain_eval_next'] = True
        config['relation_pretrain_eval_test'] = False
        config['freeze_t5_encoder'] = True
        config['freeze_t5_decoder'] = False
        config['load_semantic_encoder_to_tiger'] = True
        config['use_semantic_encoder_inputs'] = True
        if logger is not None:
            logger.info(
                'SemEnc-RLP-S3 Stage 2 active: frozen Stage-1 semantic encoder inputs -> train SID decoder; '
                'epochs=%s patience=%s val_delay=%s eval_interval=%s.',
                config['epochs'], config['patience'], config['val_delay'], config['eval_interval']
            )
        return config

    if stage in {'sid_encoder_adapt', 's3_sid_encoder_adapt'}:




        config['relation_multitask'] = False
        config['relation_next_ratio'] = 1.0
        config['relation_onehop_ratio'] = 0.0
        config['lambda_onehop'] = 0.0
        config['stage2_keep_onehop_multitask'] = False
        config['epochs'] = int(config.get('sid_encoder_adapt_epochs', config.get('stage3_encoder_epochs', config.get('epochs', 100))))
        config['patience'] = int(config.get('sid_encoder_adapt_patience', config.get('stage3_patience', 10)))
        config['val_delay'] = int(config.get('sid_encoder_adapt_val_delay', config.get('stage3_val_delay', 10)))
        config['eval_interval'] = int(config.get('sid_encoder_adapt_eval_interval', config.get('stage3_eval_interval', 1)))
        config['freeze_t5_encoder'] = False
        config['freeze_t5_decoder'] = True
        config['load_semantic_encoder_to_tiger'] = True
        config['use_semantic_encoder_inputs'] = False
        config['separate_encoder_decoder_embeddings'] = True
        if logger is not None:
            logger.info(
                'SemEnc-RLP-S3 Stage 3 active: SID-token encoder adaptation with frozen decoder; '
                'epochs=%s patience=%s val_delay=%s eval_interval=%s.',
                config['epochs'], config['patience'], config['val_delay'], config['eval_interval']
            )
        return config

    if stage == 'next_finetune':


        config['freeze_t5_encoder'] = False
        config['freeze_t5_decoder'] = False
        config['load_semantic_encoder_to_tiger'] = bool(config.get('load_semantic_encoder_to_tiger', True))
        config['use_semantic_encoder_inputs'] = False
        if bool(config.get('stage2_keep_onehop_multitask', False)):

            config['relation_multitask'] = True
            if logger is not None:
                logger.info('Four-stage SemEnc-RLP-S3 Stage 4 active with optional one-hop multitask enabled.')
        else:
            config['relation_multitask'] = False
            config['relation_next_ratio'] = 1.0
            config['relation_onehop_ratio'] = 0.0
            config['lambda_onehop'] = 0.0
            if logger is not None:
                logger.info('Four-stage SemEnc-RLP-S3 Stage 4 active: all modules unfrozen, final next-item SID generation only.')
        return config

    if stage in {'single_stage', 'multitask'}:
        if logger is not None:
            logger.info('RLP-onehop single-stage ablation active: relation ratios are read from config.')
        return config

    raise ValueError('Unknown rlp_train_stage: %s' % stage)

def main():
    _, config = parse_common_args('Train TIGER 2014')
    set_seed(config.get('rand_seed', 2024), bool(config.get('reproducibility', True)))



    config = normalize_staged_rlp_config(config, None)
    config = prepare_data(config)
    _, logger = setup_logging(config['log_dir'], config['model_name'])
    logger.info('Normalized training stage: %s', config.get('rlp_train_stage'))
    config = _ensure_existing_sid_for_training(config, logger)


    set_seed(config.get('rand_seed', 2024), bool(config.get('reproducibility', True)))
    logger.info('Configuration: %s', config)
    train_set = SeqRecDataset(config, 'train')
    valid_set = SeqRecDataset(config, 'valid')
    test_set = SeqRecDataset(config, 'test')
    tokenizer = Tokenizer(config)
    collator = TIGERCollator(tokenizer)
    workers = int(config.get('num_proc', 0))
    train_loader = DataLoader(train_set, batch_size=int(config['train_batch_size']), shuffle=True, collate_fn=collator, num_workers=workers, pin_memory=True, persistent_workers=workers > 0, drop_last=bool(config.get('drop_last', False)))
    valid_loader = DataLoader(valid_set, batch_size=int(config['eval_batch_size']), shuffle=False, collate_fn=collator, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    test_loader = DataLoader(test_set, batch_size=int(config.get('test_batch_size', config['eval_batch_size'])), shuffle=False, collate_fn=collator, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    Path(config['ckpt_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
    model = TIGER(config, tokenizer)
    if hasattr(model, 's1emb_ln_status'):
        logger.info(model.s1emb_ln_status())
    load_initial_checkpoint_if_needed(model, config, logger)
    logger.info(model.n_parameters)
    Trainer(config, model, tokenizer).fit(train_loader, valid_loader, test_loader)


if __name__ == '__main__':
    main()
