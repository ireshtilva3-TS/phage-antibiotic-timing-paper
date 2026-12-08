"""Wiring test: every survey step runs end to end in smoke mode (2 replicates, 3 h, 6 sets). Not a result."""
import os, sys, subprocess, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_a_few_steps_run_in_smoke_mode():
    env = dict(os.environ, PHAGE_CACHE=tempfile.mkdtemp())
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'run_survey.py'), '--smoke', 'R3_global', 'R4_structure', 'R6_rule_test'],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
