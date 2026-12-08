#!/bin/bash
# one-time setup: a private Python environment inside this folder
set -e
cd "$(dirname "$0")"
python3 -m venv ../.venv
../.venv/bin/pip install --quiet --upgrade pip
../.venv/bin/pip install --quiet numpy pandas scipy numba
../.venv/bin/python -c "import numpy, pandas, scipy, numba; print('ok', numpy.__version__, pandas.__version__, scipy.__version__, numba.__version__)"
