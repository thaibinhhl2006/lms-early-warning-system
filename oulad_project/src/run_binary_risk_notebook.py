"""Thực thi notebook trong kernel sạch bằng đúng Python đang gọi script."""
import json
import os
from pathlib import Path
import sys
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
local = ROOT / 'tmp' / 'week7_runtime'
for name, folder in [('JUPYTER_RUNTIME_DIR', 'jupyter'), ('IPYTHONDIR', 'ipython'),
                     ('MPLCONFIGDIR', 'matplotlib')]:
    path = local / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
kernel_dir = local / 'share' / 'jupyter' / 'kernels' / 'oulad-week7'
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / 'kernel.json').write_text(json.dumps(dict(
    argv=[sys.executable, '-X', 'utf8', '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
    display_name='OULAD week 7 local', language='python')), encoding='utf-8')
os.environ['JUPYTER_PATH'] = str(local / 'share' / 'jupyter')

import nbformat
from nbclient import NotebookClient

path = ROOT / 'binary_risk_classification.ipynb'
nb = nbformat.read(path, as_version=4)
nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.outputs, cell.execution_count = [], None


def on_cell_start(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Cell {cell_index}: {cell.source.splitlines()[0][:90]}', flush=True)


def on_cell_executed(cell, cell_index, **kwargs):
    nbformat.write(nb, path)
    for output in cell.get('outputs', []):
        if output.output_type == 'stream':
            print(output.text, end='', flush=True)


cwd = ROOT if '--project-cwd' in sys.argv else ROOT.parent
client = NotebookClient(nb, timeout=1800, kernel_name='oulad-week7',
    resources={'metadata': {'path': str(cwd)}}, on_cell_start=on_cell_start,
    on_cell_executed=on_cell_executed)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
sys.path.insert(0, str(ROOT / 'src'))
from validate_binary_risk_results import validate
from binary_risk_experiment import write_json, sha256, TABLES
validation = validate(require_manifest=True)
dependency_check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True, check=True)
frozen = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
(TABLES / '7_environment_requirements.txt').write_text(frozen, encoding='utf-8')
code_cells = [cell for cell in nb.cells if cell.cell_type == 'code']
if not all(cell.execution_count is not None and not any(o.output_type == 'error' for o in cell.outputs)
           for cell in code_cells):
    raise RuntimeError('Notebook còn cell chưa chạy hoặc có lỗi')
write_json(dict(passed=True, execution='fresh kernel; all code cells in order', code_cells=len(code_cells),
                python=sys.executable, cwd=str(cwd), completed_at_utc=datetime.now(timezone.utc).isoformat(),
                notebook_sha256=sha256(path), dependency_check=dependency_check.stdout.strip(),
                validation=validation), '7_notebook_execution')
print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)
print(f'RUN ALL OK: {path}; cwd={cwd}', flush=True)
