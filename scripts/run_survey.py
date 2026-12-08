#!/usr/bin/env python3
"""Run the Simulator A survey analyses (Results 3-8 of the paper).

    python scripts/run_survey.py --list
    python scripts/run_survey.py R3_global R5_w_sweep          # run named steps
    python scripts/run_survey.py --all                          # everything, in paper order (hours)
    python scripts/run_survey.py --smoke R3_global              # 2 replicates, 3 h, 6 sets: wiring test only

Each step writes its CSV files to results/survey/ and caches simulated cells as
.npz files in $PHAGE_CACHE (default ./phage_cache), so an interrupted run resumes.
Seeds, delays and replicate counts are fixed inside src/phage_survey/drivers.py.
"""
import os, sys, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('steps', nargs='*'); ap.add_argument('--all', action='store_true')
ap.add_argument('--list', action='store_true'); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
if a.smoke: os.environ['PHAGE_SMOKE'] = '1'
os.environ.setdefault('PHAGE_CACHE', os.path.join(ROOT, 'phage_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

ORDER = ['R3_global', 'R3b_det_vs_stoch', 'R3c_replication',
         'R4_founders', 'R4_knockouts', 'R4_route_share', 'R4_structure',
         'R5_w_sweep', 'R5_fine_w', 'R5_robust', 'R5_decision_grid', 'R5_contrasts_regret',
         'R6_robust', 'R6_phi_test', 'R6_control_bins', 'R6_rule_test', 'R6_proxy_check']
if a.list:
    print('\n'.join(ORDER)); sys.exit(0)
todo = ORDER if a.all else a.steps
if not todo: ap.error('name steps, or use --all / --list')
out = os.path.join(ROOT, 'results', 'survey' + ('_smoke' if a.smoke else '')); os.makedirs(out, exist_ok=True); os.chdir(out)
from phage_survey import drivers
for name in todo:
    fn = getattr(drivers, name, None)
    if fn is None: sys.exit(f'unknown step {name}')
    print(f'\n===== {name} =====', flush=True); t0 = time.time(); fn()
    print(f'===== {name} finished in {time.time() - t0:.0f} s =====', flush=True)
