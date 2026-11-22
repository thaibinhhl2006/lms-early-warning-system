"""Kiểm tra nguồn, số liệu, form gốc và PDF đã biên dịch; render để duyệt trực quan."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    return text.replace('\r\n', '\n').strip()


def main():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    source_zip = Path(manifest['template_zip'])
    source_pdf = Path(manifest['reference_pdf'])
    assert sha(source_zip) == manifest['template_zip_sha256']
    assert sha(source_pdf) == manifest['reference_pdf_sha256']
    with zipfile.ZipFile(source_zip) as archive:
        expected = archive.read('preamble.tex').decode('utf-8-sig').replace(
            'Báo cáo tiến độ tuần 4 - Chuẩn bị dữ liệu và mô hình đối chứng OULAD',
            'Báo cáo tiến độ tuần 5 - Thực nghiệm và đánh giá Logistic Regression').replace(
            'Báo cáo tiến độ tuần 4', 'Báo cáo tiến độ tuần 5')
        assert normalized(expected) == normalized((ROOT / 'preamble.tex').read_text(encoding='utf-8'))
    for relative, digest in manifest['inputs_sha256'].items():
        assert sha(PROJECT / relative) == digest, f'Nguồn bị thay đổi: {relative}'
        if relative.startswith('report/tables/'):
            assert sha(ROOT / 'data' / Path(relative).name) == digest
        if relative.startswith('report/figures/'):
            local_figure = manifest.get('figure_aliases', {}).get(relative, 'figures/' + Path(relative).name)
            assert sha(ROOT / local_figure) == digest
    sources = '\n'.join(p.read_text(encoding='utf-8') for p in ROOT.rglob('*.tex') if 'output' not in p.parts)
    labels = re.findall(r'\\label\{([^}]+)\}', sources)
    labels += ['fig:' + name for name in re.findall(r'\\NBfigure(?:\[[^\]]+\])?\{([^}]+)\}', sources)]
    labels += ['fig:hinh_' + name for name in re.findall(r'\\ReportFig(?:Large)?(?:\[[^\]]+\])?\{([^}]+)\}', sources)]
    labels += re.findall(r'\\ReportTableStart(?:Here)?\{[^\n]+?\}\{([^}]+)\}', sources)
    labels = [lab if lab.startswith('fig:') or lab.startswith('tab:') else 'tab:' + lab for lab in labels
              if '#' not in lab]
    references = re.findall(r'\\ref\{([^}]+)\}', sources)
    assert set(references) <= set(labels), set(references) - set(labels)
    assert set(labels) <= set(references), 'Bảng/hình chưa được dẫn chiếu: ' + str(set(labels) - set(references))
    bibkeys = set(re.findall(r'\\bibitem\{([^}]+)\}', sources))
    assert set(re.findall(r'\\cite\{([^}]+)\}', sources)) <= bibkeys
    numbers = json.loads((ROOT / 'data' / 'report_numbers.json').read_text(encoding='utf-8'))
    definitions = (ROOT / 'tables' / 'numbers.tex').read_text(encoding='utf-8')
    for name, entry in numbers.items():
        assert '\\newcommand{\\' + name + '}{' + entry['display'] + '}' in definitions
    log = (ROOT / 'output' / 'main.log').read_text(encoding='utf-8', errors='replace')
    errors = [pattern for pattern in [r'Overfull \\hbox', r'Overfull \\vbox',
              r'LaTeX Font Warning', r'Missing character:', r'undefined references',
              r'Citation .* undefined', r'LaTeX Error', r'Rerun to get cross-references right']
              if re.search(pattern, log)]
    print('LATEX_DIAGNOSTICS', errors)
    pdf_path = ROOT / 'output' / 'OULAD_Week5_Report.pdf'
    document = pymupdf.open(pdf_path)
    old_document = pymupdf.open(source_pdf)
    render_dir = ROOT / 'output' / 'preview'
    render_dir.mkdir(exist_ok=True)
    pages, outside = [], []
    for index, page in enumerate(document):
        assert abs(page.rect.width - old_document[0].rect.width) < 0.1
        assert abs(page.rect.height - old_document[0].rect.height) < 0.1
        text = page.get_text()
        images = len(page.get_images())
        assert len(text.strip()) > 70 or images > 0, f'Có thể có trang trắng: {index+1}'
        assert '\ufffd' not in text, f'Lỗi ký tự PDF trang {index+1}'
        blocks = page.get_text('dict')['blocks']
        for block in blocks:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0,y0,x1,y1 = span['bbox']
                    if x0 < -0.5 or y0 < -0.5 or x1 > page.rect.width+0.5 or y1 > page.rect.height+0.5:
                        outside.append(dict(page=index+1, text=span['text'], bbox=span['bbox']))
        pages.append(dict(page=index+1, characters=len(text), images=images))
        page.get_pixmap(matrix=pymupdf.Matrix(1.25,1.25)).save(render_dir / f'page_{index+1:02}.png')
    # Contact sheets retain every page for visual inspection without changing the report.
    for start in range(0, len(document), 9):
        sheet = pymupdf.open()
        canvas = sheet.new_page(width=900, height=1260)
        for offset, page_index in enumerate(range(start, min(start+9, len(document)))):
            col, row = offset % 3, offset // 3
            rect = pymupdf.Rect(col*300+5, row*420+5, (col+1)*300-5, (row+1)*420-5)
            canvas.show_pdf_page(rect, document, page_index)
        canvas.get_pixmap().save(render_dir / f'contact_{start//9+1}.png')
    old_fonts = {font[3].split('+')[-1] for page in old_document for font in page.get_fonts()}
    new_fonts = {font[3].split('+')[-1] for page in document for font in page.get_fonts()}
    report = dict(status='passed' if not errors and not outside else 'needs_review',
                  engine='pdfLaTeX', pdf_producer=document.metadata.get('producer'),
                  pages=len(document), original_week4_pdf_pages=len(old_document),
                  form_check='preamble equals supplied Week4 source except week/title metadata',
                  original_zip_and_pdf_unchanged=True,
                  original_inputs_unchanged=len(manifest['inputs_sha256']),
                  original_figure_bytes_preserved=True, numeric_macros_verified=len(numbers),
                  all_tables_and_figures_referenced=True,
                  undefined_references=False if not any('undefined' in e for e in errors) else True,
                  latex_diagnostics=errors, outside_page_spans=outside,
                  fonts_shared_with_week4=sorted(old_fonts & new_fonts),
                  fonts_added=sorted(new_fonts-old_fonts), page_checks=pages,
                  pdf_sha256=sha(pdf_path), visual_review='pending')
    (ROOT / 'output' / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'output' / 'report_text.txt').write_text('\n'.join(p.get_text() for p in document),encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert not errors and not outside, 'Cần xử lý cảnh báo dàn trang trước bàn giao'


if __name__ == '__main__':
    main()
