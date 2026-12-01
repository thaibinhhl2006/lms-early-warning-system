"""Restart Kernel + Run All, dùng Python đang chạy và cache trong workspace."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
local = ROOT / 'tmp' / 'week6_runtime'
for name, folder in [('JUPYTER_RUNTIME_DIR', 'jupyter'), ('IPYTHONDIR', 'ipython'),
                     ('MPLCONFIGDIR', 'matplotlib')]:
    path = local / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
kernel_dir = local / 'share' / 'jupyter' / 'kernels' / 'oulad-week6'
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / 'kernel.json').write_text(json.dumps(dict(
    argv=[sys.executable, '-X', 'utf8', '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    display_name='OULAD week 6 local', language='python')), encoding='utf-8')
os.environ['JUPYTER_PATH'] = str(local / 'share' / 'jupyter')

import nbformat
from nbclient import NotebookClient

path = ROOT / 'random_forest.ipynb'
nb = nbformat.read(path, as_version=4)
nbformat.validate(nb)


def on_cell_start(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Cell {cell_index}: {cell.source.splitlines()[0][:90]}', flush=True)


def on_cell_executed(cell, cell_index, **kwargs):
    nbformat.write(nb, path)
    for output in cell.get('outputs', []):
        if output.output_type == 'stream':
            print(output.text, end='', flush=True)


cwd = ROOT if '--project-cwd' in sys.argv else ROOT.parent
client = NotebookClient(nb, timeout=1800, kernel_name='oulad-week6',
    resources={'metadata': {'path': str(cwd)}}, on_cell_start=on_cell_start,
    on_cell_executed=on_cell_executed)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
sys.path.insert(0, str(ROOT / 'src'))
from validate_random_forest_results import validate
print(json.dumps(validate(), ensure_ascii=False, indent=2), flush=True)
print(f'RUN ALL OK: {path}; cwd={cwd}', flush=True)
