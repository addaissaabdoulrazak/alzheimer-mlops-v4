import _bootstrap
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from alzheimer_gnn.config import RESULTS_DIR,MODELS,TARGETS
from alzheimer_gnn.data import load_pairs
from alzheimer_gnn.experiment import predict_saved
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Inference CPU reelle sur une paire du test.')
    p.add_argument('--case',type=int,default=1);p.add_argument('--model',choices=MODELS,default='GNN');p.add_argument('--out',type=Path,default=RESULTS_DIR);a=p.parse_args();pred=pd.read_csv(a.out/'predictions_test.csv');row=pred[pred.cas.eq(a.case)]
    if len(row)!=1: p.error('Cas inconnu')
    r=row.iloc[0];d=load_pairs();q=d[(d.rid==r.rid)&(d.date_t0==r.date_t0)&(d.date_t1==r.date_t1)]
    if len(q)!=1: raise RuntimeError('Paire originale introuvable')
    y=predict_saved(q,a.model,a.out)[0];truth=q[TARGETS].to_numpy()[0]
    print(f'Cas {a.case} | {a.model} | {int(r.jours)} jours | mm3')
    for i,side in enumerate(['gauche','droit']): print(f'{side}: reference={truth[i]:.2f} | inference={y[i]:.2f} | erreur={abs(y[i]-truth[i]):.2f}')
    np.testing.assert_allclose(y,[r[f'{a.model}_gauche'],r[f'{a.model}_droit']],atol=.02,rtol=.0001);print('Coherence avec predictions sauvegardees : OK')
