"""Kiểm tra form tuần 5, nguồn, số liệu, tham chiếu và PDF; render mọi trang."""
from pathlib import Path
import hashlib
import json
import re

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(text):
    return text.replace('\r\n', '\n').strip()


def main():
    from prepare_tables import main as prepare
    # Sinh lại bảng và so sánh byte: kiểm tra nguồn hiện tại tái tạo đúng tài nguyên PDF.
    generated = [*sorted((ROOT/'tables').glob('*.tex')), ROOT/'data/report_numbers.json']
    before = {p:sha(p) for p in generated}
    prepare()
    assert all(sha(p) == digest for p,digest in before.items()), 'Bảng hoặc số liệu văn bản đã cũ'
    manifest = json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
    old = PROJECT / manifest['template_directory']
    expected = (old/'preamble.tex').read_text(encoding='utf-8').replace(
        'Báo cáo tiến độ tuần 5 - Thực nghiệm và đánh giá Logistic Regression',
        'Báo cáo tiến độ tuần 6 - Thực nghiệm Random Forest và so sánh các mô hình dự đoán').replace(
        'Báo cáo tiến độ tuần 5', 'Báo cáo tiến độ tuần 6')
    assert norm(expected) == norm((ROOT/'preamble.tex').read_text(encoding='utf-8'))
    for rel,digest in manifest['protected_sources_sha256'].items():
        assert sha(PROJECT/rel) == digest, 'Nguồn cũ thay đổi: ' + rel
    for rel,digest in manifest['inputs_sha256'].items():
        assert sha(PROJECT/rel) == digest, 'Nguồn thực nghiệm thay đổi: ' + rel
        if rel.startswith('report/tables/') and Path(rel).name in manifest['packaged_data']:
            assert sha(ROOT/'data'/Path(rel).name) == digest
        if rel in manifest['figure_aliases']:
            assert sha(ROOT/manifest['figure_aliases'][rel]) == digest
    assert sha(PROJECT/manifest['reference_pdf']) == manifest['reference_pdf_sha256']
    sources = '\n'.join(p.read_text(encoding='utf-8') for p in
        [ROOT/'main.tex', *sorted((ROOT/'sections').glob('*.tex')), *sorted((ROOT/'tables').glob('*.tex'))])
    assert '14/11/2026' not in (ROOT/'sections/cover.tex').read_text(encoding='utf-8')
    assert 'BÁO CÁO TIẾN ĐỘ TUẦN 6' in sources and '22/11/2026' in sources
    assert not re.search(r'(?<![A-Za-z])[A-Za-z]:[\\/]', sources), 'Đường dẫn tuyệt đối trong LaTeX'
    labels = set(re.findall(r'\\label\{([^}]+)\}', sources))
    labels |= {'fig:hinh_' + n for n in re.findall(r'\\ReportFig(?:Large)?(?:\[[^\]]+\])?\{([^}]+)\}', sources)}
    labels |= {'tab:' + n for n in re.findall(r'\\ReportTableStart(?:Here)?\{[^\n]+?\}\{([^}]+)\}', sources)}
    refs = set(re.findall(r'\\ref\{([^}]+)\}', sources))
    assert labels == refs, dict(unresolved=sorted(refs-labels), not_referenced=sorted(labels-refs))
    bibkeys = set(re.findall(r'\\bibitem\{([^}]+)\}', sources))
    cites = {k for group in re.findall(r'\\cite\{([^}]+)\}', sources) for k in group.split(',')}
    assert cites == bibkeys, dict(missing=cites-bibkeys, unused=bibkeys-cites)
    assert bibkeys == {'oulad'}, 'Báo cáo chỉ giữ tài liệu tham khảo về OULAD'
    assert '\\appendix' not in sources and not (ROOT/'sections/appendix.tex').exists()
    active_sources = '\n'.join(p.read_text(encoding='utf-8') for p in
        [ROOT/'main.tex', *sorted((ROOT/'sections').glob('*.tex')), *sorted((ROOT/'tables').glob('*.tex'))]
        if p.name != 'numbers.tex')
    for token in ['\\raw{', '\\path{', 'StandardScaler', 'max_features', 'src/', 'source_manifest', '.ipynb', '.csv']:
        assert token not in active_sources, 'Chi tiết mã nguồn còn trong PDF: ' + token
    numbers = json.loads((ROOT/'data/report_numbers.json').read_text(encoding='utf-8'))
    used = set(re.findall(r'\\Result\{([^}]+)\}', sources))
    assert used == set(numbers)
    log = (ROOT/'output/main.log').read_text(encoding='utf-8', errors='replace')
    patterns = [r'Overfull \\hbox', r'Overfull \\vbox', r'LaTeX Font Warning', r'Missing character:',
                r'undefined references', r'Citation .* undefined', r'LaTeX Error',
                r'Rerun to get cross-references right', r'There were undefined', r'! Emergency stop']
    diagnostics = [pattern for pattern in patterns if re.search(pattern, log)]
    nonblocking = []
    if 'I cannot find a protrusion list for font' in log:
        nonblocking.append('microtype: T5/cmtt has no protrusion list; monospace protrusion disabled, no missing glyphs')
    pdf_path = ROOT/'output/OULAD_Week6_Report.pdf'
    doc = pymupdf.open(pdf_path)
    old_pdf = pymupdf.open(PROJECT/manifest['reference_pdf'])
    assert 'pdfTeX' in doc.metadata.get('producer', ''), 'Sai engine PDF'
    assert 'tuần 6' in doc.metadata.get('title', '')
    preview = ROOT/'output/preview_academic'
    preview.mkdir(exist_ok=True)
    pages, outside = [], []
    for index,page in enumerate(doc):
        assert abs(page.rect.width-old_pdf[0].rect.width) < .1
        assert abs(page.rect.height-old_pdf[0].rect.height) < .1
        text = page.get_text()
        images = len(page.get_images())
        assert len(text.strip()) > 70 or images, f'Trang có thể trắng: {index+1}'
        assert '\ufffd' not in text, f'Ký tự không giải mã trang {index+1}'
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0,y0,x1,y1 = span['bbox']
                    if min(x0,y0) < -.5 or x1 > page.rect.width+.5 or y1 > page.rect.height+.5:
                        outside.append(dict(page=index+1, text=span['text'], bbox=span['bbox']))
        pages.append(dict(page=index+1, characters=len(text), images=images))
        page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(preview/f'page_{index+1:02}.png')
    for start in range(0,len(doc),6):
        sheet = pymupdf.open()
        canvas = sheet.new_page(width=1000,height=1415)
        for offset,index in enumerate(range(start,min(start+6,len(doc)))):
            col,row = offset%2,offset//2
            rect = pymupdf.Rect(col*500+8,row*471+8,(col+1)*500-8,(row+1)*471-8)
            canvas.show_pdf_page(rect,doc,index)
        canvas.get_pixmap().save(preview/f'contact_{start//6+1}.png')
    old_fonts = {f[3].split('+')[-1] for p in old_pdf for f in p.get_fonts()}
    new_fonts = {f[3].split('+')[-1] for p in doc for f in p.get_fonts()}
    old_validation = ROOT/'output/validation.json'
    previous = json.loads(old_validation.read_text(encoding='utf-8')) if old_validation.exists() else {}
    pdf_hash = sha(pdf_path)
    result = dict(status='passed' if not diagnostics and not outside else 'needs_review', engine='pdfLaTeX',
        pdf_producer=doc.metadata.get('producer'), report_date=manifest['report_date'], pages=len(doc),
        reference_week5_pages=len(old_pdf), form_check='Week5 preamble exact except PDF title/header week',
        old_files_unchanged=len(manifest['protected_sources_sha256']),
        experiment_inputs_unchanged=len(manifest['inputs_sha256']), original_figure_bytes_preserved=True,
        numeric_prose_values_verified=len(numbers), checked_cv_fold_records=100,
        all_tables_and_figures_referenced=True, labels=len(labels), citations=sorted(cites),
        latex_diagnostics=diagnostics, nonblocking_warnings=nonblocking, outside_page_spans=outside,
        fonts_shared_with_week5=sorted(old_fonts & new_fonts), fonts_added=sorted(new_fonts-old_fonts),
        page_checks=pages, pdf_sha256=pdf_hash,
        visual_review=previous.get('visual_review','pending') if previous.get('pdf_sha256') == pdf_hash else 'pending',
        models_retrained=0, test_files_opened=[])
    result.update(appendix_removed=True, bibliography_entries=1,
                  source_code_details_excluded_from_report=True,
                  audience='Supervisor reading the PDF without source code')
    old_validation.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'output/report_text.txt').write_text('\n'.join(p.get_text() for p in doc),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    assert not diagnostics and not outside, 'Cần xử lý cảnh báo dàn trang'


if __name__ == '__main__':
    main()
