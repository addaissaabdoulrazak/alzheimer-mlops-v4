import _bootstrap
from pathlib import Path
import argparse
from alzheimer_gnn.config import RESULTS_DIR
from alzheimer_gnn.experiment import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Benchmark CPU. Dossier de sortie nouveau.')
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--folds',type=int,choices=[0,3,5],default=5);p.add_argument('--out',type=Path,default=RESULTS_DIR/'reexecution');a=p.parse_args();out=a.out.resolve()
    if out.exists() and any(out.iterdir()): p.error('Dossier non vide : choisir --out vers un nouveau dossier.')
    run(a.epochs,a.folds,out);print('Demonstration :',out/'DEMO.html')
