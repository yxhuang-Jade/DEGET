import argparse
import hashlib
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path, 'r', encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a YAML mapping')
    return config


def apply_overrides(config, overrides):
    result = dict(config)
    for text in overrides:
        if not text.startswith('--') or '=' not in text:
            raise ValueError('Overrides must use --key=value, got: %s' % text)
        key, raw = text[2:].split('=', 1)
        try:
            value = yaml.safe_load(raw)
        except Exception:
            value = raw
        result[key] = value
    return result


def parse_common_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config_file', default='config_TIGER.yaml')
    parser.add_argument('--sid_file', default=None)
    args, unknown = parser.parse_known_args()


    config = apply_environment_overrides(load_config(args.config_file))
    config = apply_overrides(config, unknown)
    if args.sid_file:
        config['sid_file'] = args.sid_file
    return args, config


def _env_value(name):
    value = os.environ.get(name)
    if value is None or str(value).strip() == '':
        return None
    return value


def apply_environment_overrides(config):

    result = dict(config)
    mapping = {
        'DATASET': 'dataset',
        'DATA_DIR': 'data_dir',
        'REVIEWS_FILE': 'reviews_file',
        'META_FILE': 'meta_file',
        'SENT_EMB_MODEL': 'sent_emb_model',
    }
    for env_name, key in mapping.items():
        value = _env_value(env_name)
        if value is not None:
            result[key] = value
    return result


def dataset_key(config):
    name = str(config.get('dataset', 'Beauty'))
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in name)
    return safe or 'dataset'


def set_seed(seed, deterministic=True):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logging(log_dir, name):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%b-%d-%Y_%H-%M-%S')
    run_dir = Path(log_dir) / ('%s_%s' % (name, timestamp))
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / 'run.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(log_path, encoding='utf-8'), logging.StreamHandler()],
        force=True,
    )
    return run_dir, logging.getLogger()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def json_fingerprint(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_file():
        return str(path)
    if not path.is_dir():
        raise FileNotFoundError('Checkpoint path not found: %s' % path)
    candidates = list(path.rglob('*.pth'))
    if not candidates:
        raise FileNotFoundError('No .pth checkpoint found under %s' % path)
    best = [p for p in candidates if 'best' in p.name.lower()]
    candidates = best or candidates
    return str(max(candidates, key=lambda p: p.stat().st_mtime))


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)
