import alzheimer_gnn
import torch,pandas,sklearn,xgboost
from alzheimer_gnn import variations_hippocampiques
from alzheimer_gnn.config import ROOT
print('Package charge :',alzheimer_gnn.__file__);print('Racine :',ROOT)
print('Versions :',torch.__version__,pandas.__version__,sklearn.__version__,xgboost.__version__)
assert variations_hippocampiques(3162,3125)[0]==-37
print('Installation : OK')
