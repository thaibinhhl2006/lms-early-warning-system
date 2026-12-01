"""Kiểm tra nguồn số liệu, form kế thừa, PDF và render toàn bộ trang; không fit mô hình."""
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_experiment():
    tables = PROJECT / 'report/tables'
    read = lambda name: pd.read_csv(tables / name)
    experiment = json.loads((tables / '7_binary_experiment_manifest.json').read_text(encoding='utf-8'))
    for rel, digest in experiment['source_sha256'].items():
        assert sha(PROJECT / rel) == digest, 'Nguồn thực nghiệm đã thay đổi: ' + rel
    assert experiment['n_fits'] == 50 and experiment['test_csv_parsed'] is False
    assert experiment['n_input_features'] == 23 and experiment['threshold'] == 0.5
    assert experiment['checks']['passed']
    import nbformat
    notebook = PROJECT / 'binary_risk_classification.ipynb'
    receipt = json.loads((tables / '7_notebook_execution.json').read_text(encoding='utf-8'))
    assert receipt['passed'] and sha(notebook) == receipt['notebook_sha256']
    nb = nbformat.read(notebook, as_version=4)
    assert all(c.execution_count and not any(o.output_type == 'error' for o in c.outputs)
               for c in nb.cells if c.cell_type == 'code')
    sys.path.insert(0, str(PROJECT / 'src'))
    # Hàm chỉ tính chỉ số, không gọi validate()/audit_inputs() vốn ghi bảng thí nghiệm.
    from validate_binary_risk_results import independent_metrics
    folds = read('7_4_binary_cv_folds.csv')
    oof = read('7_4_binary_oof_predictions.csv')
    summary = read('7_5_binary_metrics_summary.csv')
    pooled = read('7_5_binary_pooled_oof_metrics.csv')
    metrics = ['macro_f1', 'recall_risk', 'precision_risk', 'f1_risk', 'balanced_accuracy',
               'average_precision', 'accuracy', 'roc_auc']
    assert len(folds) == 50 and len(oof) == 205260
    assert not oof.duplicated(['prediction_week', 'model', 'code_module', 'code_presentation', 'id_student']).any()
    assert oof.risk_probability.between(0, 1).all()
    np.testing.assert_array_equal(oof.y_pred, oof.risk_probability.ge(0.5))
    actual_rows = []
    for (week, model), part in oof.groupby(['prediction_week', 'model']):
        values, _ = independent_metrics(part.y_true, part.y_pred, part.risk_probability)
        saved = pooled[(pooled.prediction_week == week) & (pooled.model == model)].iloc[0]
        for key, value in values.items():
            np.testing.assert_allclose(saved[key], value, rtol=0, atol=1e-12)
        for fold, val in part.groupby('fold'):
            values, _ = independent_metrics(val.y_true, val.y_pred, val.risk_probability)
            saved = folds[(folds.prediction_week == week) & (folds.model == model) & (folds.fold == fold)].iloc[0]
            for key, value in values.items():
                np.testing.assert_allclose(saved[key], value, rtol=0, atol=1e-12)
            actual_rows.append(dict(prediction_week=week, model=model, fold=fold, **values))
    actual = pd.DataFrame(actual_rows)
    result = actual.groupby(['prediction_week', 'model'])[metrics].agg(['mean', 'std', 'count']).reset_index()
    result.columns = ['_'.join(filter(None, c)) for c in result.columns]
    pd.testing.assert_frame_equal(summary, result, check_dtype=False, rtol=0, atol=1e-12)
    paired = (actual[actual.model.eq('LightGBM')].set_index(['prediction_week', 'fold'])[metrics]
              - actual[actual.model.eq('XGBoost')].set_index(['prediction_week', 'fold'])[metrics]).reset_index()
    saved = read('7_6_paired_fold_deltas.csv')
    pd.testing.assert_frame_equal(saved[paired.columns], paired, check_dtype=False, rtol=0, atol=1e-12)
    result = paired.groupby('prediction_week')[metrics].agg(['mean', 'std']).reset_index()
    result.columns = ['_'.join(filter(None, c)) for c in result.columns]
    pd.testing.assert_frame_equal(read('7_6_xgb_lgbm_comparison.csv')[result.columns], result,
                                  check_dtype=False, rtol=0, atol=1e-12)
    return dict(fit_records=50, oof_records=len(oof), all_metrics_recomputed=True,
                paired_deltas_verified=True, notebook_complete=True, test_files_opened=[], models_retrained=0)


def main():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    old = PROJECT / manifest['template_directory']
    expected = (old / 'preamble.tex').read_text(encoding='utf-8').replace(
        'Báo cáo tiến độ tuần 6 - Thực nghiệm Random Forest và so sánh các mô hình dự đoán',
        'Báo cáo tiến độ tuần 7 - Phân loại nhị phân nguy cơ học tập').replace('Báo cáo tiến độ tuần 6', 'Báo cáo tiến độ tuần 7')
    assert (ROOT / 'preamble.tex').read_text(encoding='utf-8') == expected, 'Form khác ngoài tiêu đề/header tuần'
    for rel, digest in manifest['protected_sources_sha256'].items():
        assert sha(PROJECT / rel) == digest, 'Nguồn cũ thay đổi: ' + rel
    audit = audit_experiment()
    # Sinh lại hiện vật chỉ trong thư mục báo cáo mới; bảng phải giống từng byte.
    generated = list((ROOT / 'tables').glob('*.tex')) + [ROOT / 'data/report_numbers.json']
    before = {p: sha(p) for p in generated}
    from prepare_tables import main as prepare
    prepare()
    assert all(sha(p) == digest for p, digest in before.items()), 'Bảng/số liệu cần cập nhật'
    sources = '\n'.join(p.read_text(encoding='utf-8') for p in [ROOT / 'main.tex',
                       *sorted((ROOT / 'sections').glob('*.tex')), *sorted((ROOT / 'tables').glob('*.tex'))]
                       if p.name != 'numbers.tex')
    numbers = json.loads((ROOT / 'data/report_numbers.json').read_text(encoding='utf-8'))
    used = set(re.findall(r'\\Result\{([^}]+)\}', sources))
    assert used <= set(numbers), 'Thiếu macro số liệu: ' + str(used - set(numbers))
    labels = set(re.findall(r'\\label\{([^}]+)\}', sources))
    labels |= {'tab:' + k for k in re.findall(r'\\ReportTableStart(?:Here)?\{[^\n]*?\}\{([^}]+)\}', sources)}
    labels |= {'fig:hinh_' + k for k in re.findall(r'\\ReportFig(?:Large)?(?:\[[^\]]+\])?\{([^}]+)\}', sources)}
    refs = set(re.findall(r'\\ref\{([^}]+)\}', sources))
    assert labels == refs, dict(unresolved=sorted(refs-labels), not_referenced=sorted(labels-refs))
    bibkeys = set(re.findall(r'\\bibitem\{([^}]+)\}', sources))
    citations = {k for group in re.findall(r'\\cite\{([^}]+)\}', sources) for k in group.split(',')}
    assert citations == bibkeys == {'oulad', 'xgboost', 'lightgbm'}
    assert '\\appendix' not in sources
    cover = (ROOT / 'sections/cover.tex').read_text(encoding='utf-8')
    for text in ['BÁO CÁO TIẾN ĐỘ TUẦN 7', 'Nguyễn Thái Bình', '202416136', 'Nguyễn Thị Thu Giang', '30/11/2026']:
        assert text in cover
    assert not re.search(r'(?<![A-Za-z])[A-Za-z]:[\\/]', sources), 'Đường dẫn máy cục bộ trong PDF'
    log = (ROOT / 'output/main.log').read_text(encoding='utf-8', errors='replace')
    patterns = [r'Overfull \\hbox', r'Overfull \\vbox', r'LaTeX Font Warning', r'Missing character:',
                r'undefined references', r'Citation .* undefined', r'LaTeX Error',
                r'Rerun to get cross-references right', r'There were undefined', r'! Emergency stop']
    diagnostics = [pattern for pattern in patterns if re.search(pattern, log)]
    pdf = ROOT / 'output/OULAD_Week7_Report.pdf'
    document = pymupdf.open(pdf)
    reference = pymupdf.open(PROJECT / manifest['reference_pdf'])
    assert 'pdfTeX' in document.metadata.get('producer', '')
    assert 'tuần 7' in document.metadata.get('title', '')
    assert 9 <= len(document) <= 12, f'Số trang ngoài phạm vi: {len(document)}'
    preview = ROOT / 'output/preview'
    preview.mkdir(exist_ok=True)
    pages, outside, margin_overflow = [], [], []
    for index, page in enumerate(document):
        assert abs(page.rect.width - reference[0].rect.width) < 0.1
        assert abs(page.rect.height - reference[0].rect.height) < 0.1
        text = page.get_text()
        assert len(text.strip()) > 70 and '\ufffd' not in text, f'Trang trắng/ký tự lỗi: {index+1}'
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0, y0, x1, y1 = span['bbox']
                    if min(x0, y0) < -0.5 or x1 > page.rect.width + 0.5 or y1 > page.rect.height + 0.5:
                        outside.append(dict(page=index+1, text=span['text'], bbox=span['bbox']))
                    if index > 1 and y0 > 63 and y1 < 760 and (x0 < 70 or x1 > 533):
                        margin_overflow.append(dict(page=index+1, text=span['text'], bbox=span['bbox']))
        pages.append(dict(page=index+1, characters=len(text), images=len(page.get_images())))
        page.get_pixmap(matrix=pymupdf.Matrix(1.35, 1.35)).save(preview / f'page_{index+1:02}.png')
    for start in range(0, len(document), 6):
        sheet = pymupdf.open()
        canvas = sheet.new_page(width=1100, height=1555)
        for offset, index in enumerate(range(start, min(start+6, len(document)))):
            col, row = offset % 2, offset // 2
            canvas.show_pdf_page(pymupdf.Rect(col*550+8, row*518+8, (col+1)*550-8, (row+1)*518-8), document, index)
        canvas.get_pixmap().save(preview / f'contact_{start//6+1}.png')
    old_fonts = {f[3].split('+')[-1] for p in reference for f in p.get_fonts()}
    new_fonts = {f[3].split('+')[-1] for p in document for f in p.get_fonts()}
    validation_path = ROOT / 'output/validation.json'
    previous = json.loads(validation_path.read_text(encoding='utf-8')) if validation_path.exists() else {}
    result = dict(status='passed' if not diagnostics and not outside and not margin_overflow else 'needs_review',
                  pages=len(document), engine='pdfLaTeX', report_date=manifest['report_date'],
                  form_check='Exact week-6 preamble except PDF title and header week',
                  experiment_audit=audit, numeric_macros_checked=len(used), all_tables_figures_referenced=True,
                  labels=len(labels), citations=sorted(citations), old_files_unchanged=len(manifest['protected_sources_sha256']),
                  latex_diagnostics=diagnostics, outside_page_spans=outside, outside_body_margins=margin_overflow,
                  fonts_shared_with_week6=sorted(new_fonts & old_fonts), fonts_added=sorted(new_fonts - old_fonts),
                  page_checks=pages, pdf_sha256=sha(pdf),
                  visual_review=(previous.get('visual_review', 'pending') if previous.get('pdf_sha256') == sha(pdf) else 'pending'))
    validation_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'output/report_text.txt').write_text('\n'.join(p.get_text() for p in document), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    assert result['status'] == 'passed', 'Cần sửa dàn trang/font/tham chiếu trước khi đóng gói'


if __name__ == '__main__':
    main()
