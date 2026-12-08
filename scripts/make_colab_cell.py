"""Build one self-contained Colab cell for audit 5 from the repository files (no import of the repo is needed in Colab).
Usage: python scripts/make_colab_cell.py > COLAB_audit5_cell.py"""
import re, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
eng = (root / 'src/phage_survey/engine.py').read_text()
law = (root / 'src/phage_survey/law_A.py').read_text()
aud = (root / 'scripts/audits/audit5_law_on_simulator_A.py').read_text()
aud = re.sub(r"try:\s+# package layout.*?\n    pass\n", "", aud, flags=re.S)
aud = aud.replace("if __name__ == '__main__': main()", "")
head = '''# ===== Audit 5 - does the extinction law, rebuilt for Simulator A, predict Simulator A?  (single Colab cell) =====
# Paste into ONE Colab cell and run.  Needs nothing from GitHub.  Uses the 2 CPU cores of a free runtime.
# Smoke test first (about 2 minutes):  set  AUDIT5_SMOKE = '1'  on the next line, run, then set it back to '0'.
# Smoke results go to /content/audit5_out_smoke, the full run to /content/audit5_out (separate folders; re-running resumes from the caches).
# Expect roughly 1 to 1.5 hours for the full run on a free runtime. If Colab disconnects, run the cell again and it continues.
import os
os.environ['AUDIT5_SMOKE'] = '0'
os.environ['AUDIT5_OUT'] = '/content/audit5_out'
'''
tail = '''
main()
try:
    from google.colab import files
    import shutil; shutil.make_archive(OUT, 'zip', OUT); files.download(OUT + '.zip')
except Exception as e: print('download skipped:', type(e).__name__)
'''
print(head + "\n# ---------------- Simulator A engine (verbatim from the repository) ----------------\n" + eng +
      "\n# ---------------- the law, rebuilt for Simulator A ----------------\n" + law +
      "\n# ---------------- the test ----------------\n" + aud + tail)
