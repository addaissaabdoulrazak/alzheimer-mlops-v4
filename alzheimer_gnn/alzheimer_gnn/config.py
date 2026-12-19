"""Configuration unique. Le chemin est stable en installation editable."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / 'data' / 'raw'
PROCESSED_DIR = ROOT / 'data' / 'processed'
CLEAN_DIR = ROOT / 'data' / 'cleaned'
FIGURES_DIR = ROOT / 'notebooks' / 'figures'
RESULTS_DIR = ROOT / 'results'
SEED = 42
REGIONS = [('ST12SV','Amygdale G'),('ST71SV','Amygdale D'),('ST16SV','Caude G'),('ST75SV','Caude D'),('ST42SV','Pallidum G'),('ST101SV','Pallidum D'),('ST53SV','Putamen G'),('ST112SV','Putamen D'),('ST61SV','Thalamus G'),('ST120SV','Thalamus D'),('ST37SV','Ventricule lateral G'),('ST96SV','Ventricule lateral D'),('ST30SV','Ventricule inferieur G'),('ST89SV','Ventricule inferieur D'),('ST11SV','Accumbens G'),('ST70SV','Accumbens D')]
COLS = [c for c, _ in REGIONS]
FEATURES = [f'{c}_{t}' for c in COLS for t in ['t0','t1']]
TARGETS = ['delta_gauche_mm3','delta_droit_mm3']
MODELS = ['Mediane','Ridge','RandomForest','XGBoost','MLP','GNN','Sans_aretes']
