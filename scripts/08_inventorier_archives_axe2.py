from pathlib import Path
import argparse,json
import pandas as pd
from alzheimer_gnn.irm3d.archives import inventory
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--archives',type=Path,required=True); a=p.parse_args()
    if not a.archives.is_dir(): p.error('Dossier inexistant')
    reports,seen=inventory(a.archives)
    index=pd.read_csv(ROOT/'data/processed/axe2/index_paires_axe2_prive.csv')
    targets=set(index.image_id_t0.dropna().astype(int))|set(index.image_id_t1.dropna().astype(int))
    result={'archives':reports,'ids_candidats_retrouves':len(targets&set(seen)),'ids_catalogue_recherches':len(targets),'note':'Inventaire de noms uniquement, pas un controle CRC, DICOM ni preuve de qualite.'}
    out=ROOT/'data/processed/axe2'; (out/'inventaire_archives.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(result,indent=2,ensure_ascii=False))
