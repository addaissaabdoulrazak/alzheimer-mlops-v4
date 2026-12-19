from pathlib import Path
import json
from alzheimer_gnn.irm3d.index import build_index
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    print(json.dumps(build_index(ROOT, ROOT/'data/processed/axe2'),ensure_ascii=False,indent=2))
