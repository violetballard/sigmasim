"""Two-sided completeness probe on 5-node graphs (see the equivalence module).

Run from the repository root: python experiments/equivalence_probe.py
Writes results/equivalence_n5.jsonl, one line per graph.
"""
import sys, time, collections, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from sigmasim import *
from sigmasim.equivalence import equivalence_class, invariant_marks, completeness, realized_members
from sigmasim.generate import design_cells
out=open(ROOT / 'results' / 'equivalence_n5.jsonl','w')
for k in range(20):
  for c,s in design_cells():
    for L in (0,1):
        g=random_graph(np.random.default_rng([11,k,L]),5,c,L,s,degree=2.0); o=Oracle(g)
        h=sigma_mag(g,o); t=time.time(); mem=equivalence_class(h,o,max_edges=9)
        rec={"cycles":c,"selection":s,"L":L,"k":k,"edges":len(h.edges())}
        if mem is None: rec["skipped"]=True
        else:
            pag=fci(g.observed,o)
            real=realized_members(mem,list(range(len(g.observed))),o)
            rec.update(truth_in_class=any((m==h.amat).all() for m in mem), class_upper=len(mem), class_lower=len(real),
                       truth_realized=any((m==h.amat).all() for m in real))
            rec.update({"upper_"+k2:v for k2,v in completeness(pag,invariant_marks(mem)).items()})
            if real: rec.update({"lower_"+k2:v for k2,v in completeness(pag,invariant_marks(real)).items()})
        rec["sec"]=round(time.time()-t,2)
        out.write(json.dumps(rec)+"\n"); out.flush()
