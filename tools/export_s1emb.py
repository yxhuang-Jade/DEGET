import argparse, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--sid_file',required=True); p.add_argument('--item_file',required=True); p.add_argument('--output',required=True); p.add_argument('--dim',type=int,default=128); a=p.parse_args()
sid_path=Path(a.sid_file); payload=json.loads(sid_path.read_text())
vec_path=Path(payload['semantic_vector_file'])
if not vec_path.is_absolute(): vec_path=sid_path.parent/vec_path
vectors=np.load(vec_path).astype('float32')
items=json.loads(Path(a.item_file).read_text()); item_ids=sorted(int(x) for x in items)
if vectors.shape[0]!=len(item_ids): raise ValueError('vectors/items mismatch %s vs %d'%(vectors.shape,len(item_ids)))
if vectors.shape[1]!=a.dim: raise ValueError('expected dim %d, got %d'%(a.dim,vectors.shape[1]))
rows=max(item_ids)+1; aligned=np.zeros((rows,a.dim),dtype='float32')
for row,item_id in enumerate(item_ids): aligned[item_id]=vectors[row]
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); np.save(out,aligned)
print('[DEGET][S1Emb] source=%s shape=%s output=%s'%(vec_path,aligned.shape,out))
