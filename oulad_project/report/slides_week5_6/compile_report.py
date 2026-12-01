"""Compile and render the two local documents with the existing TinyTeX install."""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys

import pymupdf as fitz
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
TEX = WORKSPACE / '.venv/tex-toolchain'
engine = shutil.which('pdflatex') or str(TEX / 'TinyTeX/bin/windows/pdflatex.exe')
env = os.environ.copy()
env.update(TEXMFVAR=str(TEX / 'local-var'), TEXMFCONFIG=str(TEX / 'local-config'), TEXMFHOME=str(TEX / 'local-home'))
env['PATH'] = str(Path(engine).parent) + os.pathsep + env.get('PATH', '')
output = HERE / 'output'
output.mkdir(exist_ok=True)
for document in ['main', 'speaker_notes']:
    for pass_number in [1, 2]:
        run = subprocess.run([engine, '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=output', document + '.tex'],
                             cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = run.stdout.decode('utf-8', errors='replace')
        (output / f'{document}_pass_{pass_number}.txt').write_text(log, encoding='utf-8')
        if run.returncode:
            print('\n'.join(log.splitlines()[-14:]))
            sys.exit(run.returncode)
        print(f'Compiled {document}, pass {pass_number}', flush=True)

report = {}
for name in ['main', 'speaker_notes']:
    pdf = fitz.open(output / (name + '.pdf'))
    text = '\n'.join(page.get_text() for page in pdf)
    (output / (name + '_text.txt')).write_text(text, encoding='utf-8')
    log = (output / (name + '.log')).read_text(encoding='utf-8', errors='replace')
    warnings = re.findall(r'(?:Overfull \\[hv]box[^\n]*|LaTeX Warning:[^\n]*)', log)
    report[name] = {'pages': len(pdf), 'warnings': warnings, 'outside_page_text': []}
    for i, page in enumerate(pdf):
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0, y0, x1, y1 = span['bbox']
                    if x0 < -.5 or y0 < -.5 or x1 > page.rect.width + .5 or y1 > page.rect.height + .5:
                        report[name]['outside_page_text'].append({'page': i + 1, 'text': span['text'], 'bbox': span['bbox']})
    if name == 'main':
        expected_pages = len(json.loads((HERE / 'speaker_script.json').read_text(encoding='utf-8'))) + 1
        assert len(pdf) == expected_pages, f'Expected {expected_pages} pages, got {len(pdf)}'
        preview = output / 'preview'
        preview.mkdir(exist_ok=True)
        for i, page in enumerate(pdf):
            page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), alpha=False).save(preview / f'page_{i+1:02}.png')
        for start in range(0, len(pdf), 9):
            sheet = Image.new('RGB', (1800, 1100), '#DFE5EB')
            draw = ImageDraw.Draw(sheet)
            for index in range(start, min(start + 9, len(pdf))):
                thumb = Image.open(preview / f'page_{index+1:02}.png')
                thumb.thumbnail((580, 326))
                col, row = (index-start) % 3, (index-start) // 3
                x, y = 10 + col * 600, 25 + row * 365
                sheet.paste(thumb, (x, y))
                draw.text((x, y - 17), f'PDF page {index+1} / content slide {index}', fill='#173B55')
            sheet.save(preview / f'contact_{start//9+1}.png')
    pdf.close()
(output / 'pdf_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
