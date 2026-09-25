import argparse
import os
import sys
from pathlib import Path

import yaml

p = argparse.ArgumentParser()
p.add_argument('--config_file', required=True)
a = p.parse_args()
with open(a.config_file, 'r', encoding='utf-8') as handle:
    config = yaml.safe_load(handle)
value = os.environ.get('SENT_EMB_MODEL') or config['sent_emb_model']
path = Path(str(value)).expanduser()
if 'xxx' in path.parts or not path.is_dir():
    sys.exit('Set SENT_EMB_MODEL to the local Sentence-T5-base directory, replacing /xxx/sentence-t5-base.')
if not (path / 'modules.json').is_file():
    sys.exit('SENT_EMB_MODEL must contain the Sentence-Transformers modules.json file.')
print('[Sentence-T5] %s' % path.resolve())
