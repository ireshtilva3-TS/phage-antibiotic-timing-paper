import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('PHAGE_CACHE', os.path.join(ROOT, 'phage_cache'))

def pytest_addoption(parser):
    parser.addoption('--runslow', action='store_true', default=False, help='run tests that take several minutes')

def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: takes several minutes (full 350-set run)')

def pytest_collection_modifyitems(config, items):
    import pytest
    if config.getoption('--runslow'): return
    skip = pytest.mark.skip(reason='needs --runslow')
    for it in items:
        if 'slow' in it.keywords: it.add_marker(skip)
