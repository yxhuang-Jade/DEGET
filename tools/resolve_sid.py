import argparse, json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--cache_root',required=True); p.add_argument('--dataset',required=True); a=p.parse_args()
d=Path(a.cache_root)/a.dataset; pointer=d/'ACTIVE_SID.json'
if pointer.exists():
    obj=json.loads(pointer.read_text())
    for key in ('sid_file_absolute','sid_file','sid_path'):
        value=obj.get(key)
        if value:
            q=Path(value)
            if not q.is_absolute(): q=Path.cwd()/q
            if q.exists(): print(q.resolve()); raise SystemExit(0)
cands=sorted(d.glob('*.sid.json'), key=lambda x:x.stat().st_mtime, reverse=True)
if not cands: raise SystemExit('No SID file under %s'%d)
print(cands[0].resolve())
