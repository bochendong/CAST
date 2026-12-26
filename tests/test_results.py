"""Check the quick reproduction command against the documented paper results."""
from pathlib import Path
import subprocess
import sys


def test_main_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    table = subprocess.check_output(
        [sys.executable, '-I', str(root / 'scripts/check_results.py')],
        cwd=tmp_path, text=True, encoding='utf-8',
    )
    assert len(table.splitlines()) == 8
    assert '| CAST | 60.32 ± 0.16 | 76.97 ± 0.06 |' in table
    assert table in (root / 'README.md').read_text(encoding='utf-8')
