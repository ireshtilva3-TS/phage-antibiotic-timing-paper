"""Run the delivered N29 cell locally (no Colab, no Drive). Nothing in the cell is changed. Reads real/step45_predictions.csv, writes to ../runs/n29_out (new files step90n29_*)."""
import sys, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, '..', 'runs', 'n29_out'); os.makedirs(out, exist_ok=True)
shutil.copy(os.path.join(here, '..', 'data', 'step45_predictions.csv'), os.path.join(out, 'step45_predictions.csv'))
g = {'__name__': '__main__', 'OUT': out, 'OUT6': out}
exec(compile(open(os.path.join(here, 'cell6prep_sim5.py')).read(), 'cell6prep_sim5.py', 'exec'), g)
exec(compile(open(os.path.join(here, 'step90n29_cell.py')).read(), 'step90n29_cell.py', 'exec'), g)
