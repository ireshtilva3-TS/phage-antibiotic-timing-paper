import subprocess, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_chain_numbers_recompute_from_archived_tables():
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'check_paper_numbers.py')], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    assert '0 FAIL' in r.stdout
