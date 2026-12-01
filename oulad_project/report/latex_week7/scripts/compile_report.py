"""Biên dịch pdfLaTeX ba lần bằng toolchain hiện có, không cần PowerShell script policy."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def engine_and_env():
    env = os.environ.copy()
    portable = PROJECT.parent / '.venv/tex-toolchain/TinyTeX/bin/windows/pdflatex.exe'
    engine = shutil.which('pdflatex') or (str(portable) if portable.exists() else None)
    if engine is None:
        raise RuntimeError('Cần pdfLaTeX; hoặc tải ZIP lên Overleaf, chọn main.tex và pdfLaTeX.')
    if Path(engine).resolve() == portable.resolve():
        local = PROJECT.parent / '.venv/tex-toolchain'
        for key, folder in [('TEXMFVAR', 'local-var'), ('TEXMFCONFIG', 'local-config'), ('TEXMFHOME', 'local-home')]:
            (local / folder).mkdir(exist_ok=True)
            env[key] = str(local / folder)
    env['PATH'] = str(Path(engine).parent) + os.pathsep + env.get('PATH', '')
    return engine, env


def compile_in(directory, output='output'):
    directory = Path(directory).resolve()
    out = directory / output
    out.mkdir(parents=True, exist_ok=True)
    engine, env = engine_and_env()
    for index in range(1, 4):
        completed = subprocess.run([engine, '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
                                    f'-output-directory={output}', 'main.tex'],
                                   cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = completed.stdout.decode('utf-8', errors='replace')
        (out / f'pass_{index}.txt').write_text(text, encoding='utf-8')
        if completed.returncode:
            print(text[-6000:])
            raise RuntimeError(f'pdfLaTeX pass {index} thất bại: {directory}')
        print(f'pdfLaTeX pass {index} OK ({directory.name})', flush=True)
    return out / 'main.pdf'


if __name__ == '__main__':
    pdf = compile_in(ROOT)
    shutil.copyfile(pdf, ROOT / 'output/OULAD_Week7_Report.pdf')
    print('PDF:', ROOT / 'output/OULAD_Week7_Report.pdf')
