import ast
import gzip
import hashlib
import html
import json
import os
import re
import shutil
import urllib.request
import urllib.error
import statistics
from collections import defaultdict
from pathlib import Path


AMAZON_2014_CATEGORY_ALIASES = {
    'Beauty': 'Beauty',
    'beauty': 'Beauty',
    'Sports': 'Sports_and_Outdoors',
    'sports': 'Sports_and_Outdoors',
    'Sports_and_Outdoors': 'Sports_and_Outdoors',
    'Toys': 'Toys_and_Games',
    'toys': 'Toys_and_Games',
    'Toys_and_Games': 'Toys_and_Games',
    'CDs': 'CDs_and_Vinyl',
    'cds': 'CDs_and_Vinyl',
    'CDs_and_Vinyl': 'CDs_and_Vinyl',
}

OUTPUT_PATH_KEYS = (
    'ckpt_dir',
    'log_dir',
    'tensorboard_log_dir',
    'results_dir',
)


def amazon2014_download_category(dataset):

    dataset = str(dataset)
    return AMAZON_2014_CATEGORY_ALIASES.get(dataset, dataset)


def dataset_key(config):
    name = str(config.get('dataset', 'Beauty'))
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in name)
    return safe or 'dataset'


def _path_contains_dataset(path, dataset):
    try:
        return str(dataset) in Path(str(path)).parts
    except Exception:
        return False


def _append_dataset_to_output_paths(config):

    if not bool(config.get('separate_dataset_outputs', True)):
        return config
    dataset = dataset_key(config)
    result = dict(config)
    for key in OUTPUT_PATH_KEYS:
        value = result.get(key)
        if value in (None, '', 'null', 'none'):
            continue
        if not _path_contains_dataset(value, dataset):
            result[key] = str(Path(str(value)).expanduser() / dataset)
    sem_dir = result.get('semantic_encoder_pretrain_dir')
    if sem_dir not in (None, '', 'null', 'none') and not _path_contains_dataset(sem_dir, dataset):
        old_sem_dir = Path(str(sem_dir)).expanduser()
        new_sem_dir = old_sem_dir / dataset
        result['semantic_encoder_pretrain_dir'] = str(new_sem_dir)
        ckpt = result.get('semantic_encoder_checkpoint')
        if ckpt in (None, '', 'null', 'none'):
            result['semantic_encoder_checkpoint'] = str(new_sem_dir / 'best.pth')
        else:
            ckpt_path = Path(str(ckpt)).expanduser()
            if not _path_contains_dataset(ckpt_path, dataset):
                result['semantic_encoder_checkpoint'] = str(new_sem_dir / ckpt_path.name)
    return result


def _read_json_like_lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                try:
                    yield ast.literal_eval(line)
                except Exception as exc:
                    raise ValueError('Invalid record at %s:%d' % (path, line_no)) from exc


def resolve_dataset_dir(config):
    base = Path(str(config['data_dir'])).expanduser()
    dataset = str(config['dataset'])
    if (base / ('%s.inter.json' % dataset)).exists():
        return base
    if (base / dataset / ('%s.inter.json' % dataset)).exists():
        return base / dataset
    return base / dataset


def _download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    filename = path.name
    candidates = [url]
    mirror = os.environ.get('AMAZON2014_MIRROR_URL', '').strip()
    if mirror:
        if '{filename}' in mirror:
            candidates.append(mirror.replace('{filename}', filename))
        else:
            candidates.append(mirror.rstrip('/') + '/' + filename)
    checksums = {
        'reviews_Beauty_5.json.gz': 'e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe',
        'meta_Beauty.json.gz': 'c7977dc0e0ead14ac7df8c1c6de74da00e4bebfad87a0f0c5763d4c5bc9b53a0',
    }
    if filename in checksums:
        endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
        candidates.append(endpoint + '/datasets/cmulgy/beauty/resolve/main/' + filename)
    errors = []
    timeout = float(os.environ.get('DATA_DOWNLOAD_TIMEOUT', '30'))
    for candidate in dict.fromkeys(candidates):
        try:
            print('[Amazon2014] downloading %s' % candidate, flush=True)
            request = urllib.request.Request(candidate, headers={'User-Agent': 'DEGET-data-download'})
            with urllib.request.urlopen(request, timeout=timeout) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target)
            if filename in checksums:
                digest = hashlib.sha256()
                with temporary.open('rb') as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b''):
                        digest.update(block)
                if digest.hexdigest() != checksums[filename]:
                    raise ValueError('SHA256 mismatch for %s' % filename)
            if filename.endswith('.gz'):
                with gzip.open(temporary, 'rb') as handle:
                    first = handle.readline()
                    if not first:
                        raise ValueError('Empty dataset: %s' % filename)
                    try:
                        record = json.loads(first)
                    except (ValueError, UnicodeError):
                        record = ast.literal_eval(first.decode('utf-8'))
                    required = {'reviewerID', 'asin', 'unixReviewTime'} if filename.startswith('reviews_') else {'asin'}
                    if not isinstance(record, dict) or not required.issubset(record):
                        raise ValueError('Unexpected Amazon 2014 schema: %s' % filename)
                    while handle.read(1024 * 1024):
                        pass
            temporary.replace(path)
            return
        except (OSError, ValueError, SyntaxError, EOFError, urllib.error.URLError) as exc:
            temporary.unlink(missing_ok=True)
            errors.append('%s: %s' % (candidate, exc))
            print('[Amazon2014] download failed; trying the next source if available: %s' % exc, flush=True)
    raise RuntimeError(
        'Could not download %s. Set AMAZON2014_MIRROR_URL to a mirror of the original '
        '2014 raw files, or supply REVIEWS_FILE and META_FILE.\n%s'
        % (filename, '\n'.join(errors))
    )


def ensure_actionpiece_2014_data(config):

    target_dir = resolve_dataset_dir(config)
    dataset = str(config['dataset'])
    inter_path = target_dir / ('%s.inter.json' % dataset)
    item_path = target_dir / ('%s.item.json' % dataset)
    if inter_path.exists() and item_path.exists():
        return target_dir

    if str(config.get('data_mode', 'local_processed')).lower() != 'actionpiece_2014':
        raise FileNotFoundError(
            'Processed data not found at %s. Set data_mode=actionpiece_2014 or fix data_dir.'
            % target_dir
        )

    raw_dir = target_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    download_category = amazon2014_download_category(dataset)
    reviews_path = config.get('reviews_file')
    meta_path = config.get('meta_file')
    if not reviews_path or str(reviews_path).lower() == 'null':
        reviews_path = raw_dir / ('reviews_%s_5.json.gz' % download_category)
        if not Path(reviews_path).exists():
            _download(
                'https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_%s_5.json.gz' % download_category,
                reviews_path,
            )
    if not meta_path or str(meta_path).lower() == 'null':
        meta_path = raw_dir / ('meta_%s.json.gz' % download_category)
        if not Path(meta_path).exists():
            _download(
                'https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_%s.json.gz' % download_category,
                meta_path,
            )


    grouped = {}
    for order, record in enumerate(_read_json_like_lines(reviews_path)):
        user = record.get('reviewerID') or record.get('user_id')
        item = record.get('asin') or record.get('item_id')
        timestamp = record.get('unixReviewTime') or record.get('timestamp') or 0
        if user is None or item is None:
            continue
        user = str(user)
        grouped.setdefault(user, []).append((str(item), int(timestamp), int(order)))
    if not grouped:
        raise RuntimeError('No interactions were read from %s' % reviews_path)

    user2id = {'[PAD]': 0}
    item2id = {'[PAD]': 0}
    sequences = {}
    for raw_user, rows in grouped.items():
        rows.sort(key=lambda x: (x[1], x[2]))
        if raw_user not in user2id:
            user2id[raw_user] = len(user2id)
        mapped = []
        for raw_item, _, _ in rows:
            if raw_item not in item2id:
                item2id[raw_item] = len(item2id)
            mapped.append(item2id[raw_item])
        if len(mapped) >= 3:
            sequences[str(user2id[raw_user])] = mapped
    if not sequences:
        raise RuntimeError('No user sequence with length >= 3 after processing')

    raw_metadata = {}
    for record in _read_json_like_lines(meta_path):
        asin = record.get('asin') or record.get('item_id')
        if asin is not None and str(asin) in item2id:
            raw_metadata[str(asin)] = record

    metadata = {}
    for raw_item, iid in sorted(item2id.items(), key=lambda x: x[1]):
        if raw_item == '[PAD]':
            continue
        record = raw_metadata.get(raw_item, {})
        metadata[str(iid)] = {
            'raw_item_id': raw_item,
            'title': record.get('title', ''),
            'price': record.get('price', ''),
            'brand': record.get('brand', ''),
            'feature': record.get('feature', []),
            'categories': record.get('categories', []),
            'description': record.get('description', ''),
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    with open(inter_path, 'w', encoding='utf-8') as handle:
        json.dump(sequences, handle, ensure_ascii=False)
    with open(item_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, ensure_ascii=False)
    with open(target_dir / ('%s.item2id' % dataset), 'w', encoding='utf-8') as handle:
        json.dump(item2id, handle, ensure_ascii=False)
    with open(target_dir / ('%s.user2id' % dataset), 'w', encoding='utf-8') as handle:
        json.dump(user2id, handle, ensure_ascii=False)
    return target_dir


def _metadata_present(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() != 'nan'
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def report_preprocessed_dataset(config, directory, status='REUSED'):

    directory = Path(directory)
    dataset = str(config['dataset'])
    inter_path = directory / ('%s.inter.json' % dataset)
    item_path = directory / ('%s.item.json' % dataset)
    with open(inter_path, 'r', encoding='utf-8') as handle:
        interactions = json.load(handle)
    with open(item_path, 'r', encoding='utf-8') as handle:
        metadata = json.load(handle)

    lengths = [len(seq) for seq in interactions.values()]
    n_users = len(lengths)
    n_items = len(metadata)
    n_interactions = sum(lengths)
    possible = max(n_users * n_items, 1)
    density = float(n_interactions) / float(possible)
    sparsity = 1.0 - density


    train_prefix_interactions = sum(max(length - 2, 0) for length in lengths)
    valid_targets = sum(1 for length in lengths if length >= 3)
    test_targets = valid_targets
    split_total = max(train_prefix_interactions + valid_targets + test_targets, 1)


    train_samples = sum(max(length - 3, 0) for length in lengths)
    valid_samples = valid_targets
    test_samples = test_targets
    sample_total = max(train_samples + valid_samples + test_samples, 1)

    fields = ['title', 'price', 'brand', 'categories']
    coverage = {}
    for field in fields:
        count = sum(1 for row in metadata.values() if _metadata_present(row.get(field)))
        coverage[field] = {'count': count, 'ratio': float(count) / float(max(n_items, 1))}

    stats = {
        'status': str(status),
        'dataset': dataset,
        'raw_download_category': amazon2014_download_category(dataset),
        'processed_dir': str(directory.resolve()),
        'num_users': n_users,
        'num_items': n_items,
        'num_interactions': n_interactions,
        'density': density,
        'sparsity': sparsity,
        'sequence_length': {
            'min': min(lengths) if lengths else 0,
            'mean': statistics.mean(lengths) if lengths else 0.0,
            'median': statistics.median(lengths) if lengths else 0.0,
            'max': max(lengths) if lengths else 0,
        },
        'leave_two_out_interactions': {
            'train': train_prefix_interactions,
            'valid': valid_targets,
            'test': test_targets,
            'train_ratio': train_prefix_interactions / split_total,
            'valid_ratio': valid_targets / split_total,
            'test_ratio': test_targets / split_total,
        },
        'prefix_next_samples': {
            'train': train_samples,
            'valid': valid_samples,
            'test': test_samples,
            'train_ratio': train_samples / sample_total,
            'valid_ratio': valid_samples / sample_total,
            'test_ratio': test_samples / sample_total,
        },
        'metadata_coverage': coverage,
    }
    stats_path = directory / ('%s.preprocess_stats.json' % dataset)
    with open(stats_path, 'w', encoding='utf-8') as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print('[Amazon2014][%s] dataset=%s raw_category=%s' % (status, dataset, stats['raw_download_category']))
    print('[Amazon2014] processed_dir=%s' % stats['processed_dir'])
    print('[Amazon2014] users=%d items=%d interactions=%d density=%.8f sparsity=%.8f' % (
        n_users, n_items, n_interactions, density, sparsity))
    print('[Amazon2014] sequence_length min=%d mean=%.6f median=%.6f max=%d' % (
        stats['sequence_length']['min'], stats['sequence_length']['mean'],
        stats['sequence_length']['median'], stats['sequence_length']['max']))
    print('[Amazon2014] leave-two-out interactions train=%d (%.4f%%) valid=%d (%.4f%%) test=%d (%.4f%%)' % (
        train_prefix_interactions, 100.0 * train_prefix_interactions / split_total,
        valid_targets, 100.0 * valid_targets / split_total,
        test_targets, 100.0 * test_targets / split_total))
    print('[Amazon2014] prefix-next samples train=%d (%.4f%%) valid=%d (%.4f%%) test=%d (%.4f%%)' % (
        train_samples, 100.0 * train_samples / sample_total,
        valid_samples, 100.0 * valid_samples / sample_total,
        test_samples, 100.0 * test_samples / sample_total))
    for field in fields:
        row = coverage[field]
        print('[Amazon2014] metadata %-12s %d/%d (%.4f%%)' % (
            field, row['count'], n_items, 100.0 * row['ratio']))
    print('[Amazon2014] stats_json=%s' % stats_path)
    return stats


def prepare_data(config):
    requested = resolve_dataset_dir(config)
    dataset = str(config['dataset'])
    existed = (requested / ('%s.inter.json' % dataset)).exists() and (requested / ('%s.item.json' % dataset)).exists()
    directory = ensure_actionpiece_2014_data(config)
    result = dict(config)
    result['data_dir'] = str(directory)
    result['amazon2014_raw_dataset'] = amazon2014_download_category(result['dataset'])
    report_preprocessed_dataset(result, directory, status='REUSED' if existed else 'BUILT')
    return _append_dataset_to_output_paths(result)


def _pctx_clean_text(raw_text):

    if isinstance(raw_text, list):
        text = ', '.join(map(str, raw_text))
    else:
        text = str(raw_text)
    text = html.unescape(text)
    text = text.strip()
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[\n\t]', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'[^\x00-\x7F]', ' ', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()


def _flatten_metadata_value(value):
    if value is None:
        return ''


    if isinstance(value, list):
        pieces = []
        for child in value:
            text = _flatten_metadata_value(child)
            if text:
                pieces.append(text)
        return ', '.join(pieces)
    return _pctx_clean_text(value)


def metadata_to_text(record, fields):
    required_fields = ['title', 'price', 'brand', 'categories']
    if list(fields) != required_fields:
        raise ValueError(
            'DEGET requires four metadata fields in this exact order: %r, got %r'
            % (required_fields, list(fields))
        )
    values = []
    for field in required_fields:
        text = _flatten_metadata_value(record.get(field, '')).strip()
        if text and text.lower() != 'nan':
            values.append(text.rstrip('. ') + '.')
    return ' '.join(values) if values else '[NO_METADATA]'
