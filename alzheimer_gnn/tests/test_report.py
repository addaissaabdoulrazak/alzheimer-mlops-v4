import pandas as pd
import pytest
from alzheimer_gnn.config import RESULTS_DIR,MODELS

pytestmark = pytest.mark.private

def test_report_exists():
    assert (RESULTS_DIR/'DEMO.html').is_file()
    assert 'Predictions enregistrees' in (RESULTS_DIR/'DEMO.html').read_text(encoding='utf-8')
    m=pd.read_csv(RESULTS_DIR/'metriques_test.csv');assert len(m)==14 and set(m.modele)==set(MODELS)
