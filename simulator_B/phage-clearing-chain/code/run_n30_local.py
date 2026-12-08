"""Run the delivered N30 cell on a local machine (no Colab, no Google Drive). Nothing in the cell is changed.
  python3 run_n30_local.py            real run (about 2-3 h; resumable: run it again after any interruption)
  python3 run_n30_local.py --smoke    tiny run (3 cells, 30 wells; about 7 min; results not meaningful)
Real-run fingerprint printed by the sandbox build: DESIGN b895ba42deb6fd6553025ed54738aba12805a1110a54ac341ee1cc9b1750676a (first 16: b895ba42deb6fd65)
"""
import sys, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
smoke = '--smoke' in sys.argv
out = os.path.join(here, '..', 'runs', 'n30_smoke_out' if smoke else 'n30_out'); os.makedirs(out, exist_ok=True)
csv = os.path.join(here, '..', 'data', 'step45_predictions.csv')
shutil.copy(csv, os.path.join(out, 'step45_predictions.csv'))
g = {'__name__': '__main__', 'OUT': out, 'OUT6': out}
exec(compile(open(os.path.join(here, 'cell6prep_sim5.py')).read(), 'cell6prep_sim5.py', 'exec'), g)
src = open(os.path.join(here, 'step90n30_cell.py')).read()
if smoke:
    assert 'SMOKE30 = False' in src; src = src.replace('SMOKE30 = False', 'SMOKE30 = True', 1)
exec(compile(src, 'step90n30_cell.py', 'exec'), g)
