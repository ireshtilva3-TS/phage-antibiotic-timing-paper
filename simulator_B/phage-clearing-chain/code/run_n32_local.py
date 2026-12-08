"""Run the delivered N32 cell on a local machine (no Colab, no Google Drive). Nothing in the cell is changed.
  python3 run_n32_local.py            real run (about 4-6 h; resumable: run it again after any interruption)
  python3 run_n32_local.py --smoke    tiny run (3 cells, 30 wells; about 6 min; results not meaningful)
Registered design fingerprint: b9fc891d1b8e308f (first 16 of the DESIGN sha256 printed by the cell)
Smoke design fingerprint (as registered): b8ac4b3bdc9546ef
"""
import sys, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
smoke = '--smoke' in sys.argv
out = os.path.join(here, '..', 'runs', 'n32_smoke_out' if smoke else 'n32_out'); os.makedirs(out, exist_ok=True)
csv = os.path.join(here, '..', 'data', 'step45_predictions.csv')
shutil.copy(csv, os.path.join(out, 'step45_predictions.csv'))
g = {'__name__': '__main__', 'OUT': out, 'OUT6': out}
exec(compile(open(os.path.join(here, 'cell6prep_sim5.py')).read(), 'cell6prep_sim5.py', 'exec'), g)
src = open(os.path.join(here, 'step90n32_cell.py')).read()
if smoke:
    assert 'SMOKE32 = False' in src; src = src.replace('SMOKE32 = False', 'SMOKE32 = True', 1)
exec(compile(src, 'step90n32_cell.py', 'exec'), g)
