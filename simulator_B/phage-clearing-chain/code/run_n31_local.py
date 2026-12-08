"""Run the delivered N31 cell on a local machine (no Colab, no Google Drive). Nothing in the cell is changed.
  python3 run_n31_local.py            real run (about 3-4 h; resumable: run it again after any interruption)
  python3 run_n31_local.py --smoke    tiny run (3 cells, 30 wells; about 6 min; results not meaningful)
Real-run fingerprint printed by the sandbox build: DESIGN 88a438b9daee7cfe3c00f34c32d9cb5ac3b0db63609217ad12918c63cb997e70 (first 16: 88a438b9daee7cfe)
Smoke fingerprints printed by the sandbox build: DESIGN 603781d6ae48209e, STATE 5d7fd79441abd588
"""
import sys, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
smoke = '--smoke' in sys.argv
out = os.path.join(here, '..', 'runs', 'n31_smoke_out' if smoke else 'n31_out'); os.makedirs(out, exist_ok=True)
csv = os.path.join(here, '..', 'data', 'step45_predictions.csv')
shutil.copy(csv, os.path.join(out, 'step45_predictions.csv'))
g = {'__name__': '__main__', 'OUT': out, 'OUT6': out}
exec(compile(open(os.path.join(here, 'cell6prep_sim5.py')).read(), 'cell6prep_sim5.py', 'exec'), g)
src = open(os.path.join(here, 'step90n31_cell.py')).read()
if smoke:
    assert 'SMOKE31 = False' in src; src = src.replace('SMOKE31 = False', 'SMOKE31 = True', 1)
exec(compile(src, 'step90n31_cell.py', 'exec'), g)
