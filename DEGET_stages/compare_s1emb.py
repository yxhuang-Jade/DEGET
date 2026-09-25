import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--new', required=True)
p.add_argument('--reference', required=True)
a=p.parse_args()
new=np.load(a.new)
ref=np.load(a.reference)
if new.shape != ref.shape:
    raise SystemExit(f'[DEGET][ERROR] S1Emb shape mismatch: {new.shape} vs {ref.shape}')
if not np.array_equal(new, ref):
    diff=float(np.max(np.abs(new-ref)))
    raise SystemExit(f'[DEGET][ERROR] S1Emb differs from canonical main-share S1Emb; max_abs_diff={diff:.9e}')
print(f'[DEGET][AUDIT] T-stage S1Emb exactly equals canonical main-share S1Emb; shape={new.shape}')
