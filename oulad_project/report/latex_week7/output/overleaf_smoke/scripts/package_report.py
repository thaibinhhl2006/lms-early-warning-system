"""Đóng gói nguồn độc lập và thử biên dịch chính ZIP đã trích xuất."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import pymupdf

from compile_report import compile_in

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation = json.loads((ROOT / 'output/validation.json').read_text(encoding='utf-8'))
    assert validation['status'] == validation['visual_review'] == 'passed'
    pdf = ROOT / 'output/OULAD_Week7_Report.pdf'
    assert sha(pdf) == validation['pdf_sha256']
    manifest_path = ROOT / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    project = ROOT.parents[1]
    for rel, digest in manifest['protected_sources_sha256'].items():
        assert sha(project / rel) == digest, 'Nguồn cũ đã thay đổi: ' + rel
    manifest.update(reference_pdf_sha256=sha(project / manifest['reference_pdf']),
                    packaged_data=sorted(p.name for p in (ROOT / 'data').iterdir()),
                    figure_derivations={
                        'figures/hinh_1.png': 'Mean and sample std of saved week-7 fold metrics; F1 Risk / Macro-F1',
                        'figures/hinh_2.png': 'Byte copy of report/figures/7_5_risk_recall_precision.png',
                        'figures/hinh_3.png': 'Byte copy of report/figures/7_5_confusion_matrices.png',
                        'figures/hinh_4.png': 'Precision-recall curves from saved week-4/8 OOF probabilities; no threshold selection'},
                    generated_tables_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT / 'tables').glob('*.tex'))},
                    generated_figures_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT / 'figures').glob('*.png'))},
                    inputs_sha256={p.relative_to(project).as_posix(): sha(p) for p in
                                   [*(project / 'report/tables').glob('7_*.csv'),
                                    project / 'binary_risk_classification.ipynb',
                                    project / 'report/tables/7_binary_experiment_manifest.json']})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    destination = REPORT / 'OULAD_Week7_Report.pdf'
    shutil.copyfile(pdf, destination)
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and 'output' not in p.relative_to(ROOT).parts
                   and '__pycache__' not in p.parts and p.suffix not in ['.pyc', '.zip'])
    archive_path = REPORT / 'OULAD_Week7_pdfLaTeX_Overleaf.zip'
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    smoke = ROOT / 'output/overleaf_smoke'
    smoke.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert all(name in names for name in ['main.tex', 'preamble.tex', 'sections/cover.tex'])
        assert not any('oof_predictions' in name or 'data/raw/' in name or name.endswith('.ipynb') for name in names)
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            assert hashlib.sha256(archive.read(rel)).hexdigest() == sha(path)
            target = (smoke / rel).resolve()
            assert target.is_relative_to(smoke.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(rel))
    independent_pdf = compile_in(smoke, 'build')
    with pymupdf.open(pdf) as expected, pymupdf.open(independent_pdf) as actual:
        assert len(actual) == len(expected)
        assert [p.get_text() for p in actual] == [p.get_text() for p in expected]
        for index in range(len(expected)):
            # Hình và font phải giống sau khi biên dịch nguồn trong ZIP, bỏ qua metadata thời gian.
            a = actual[index].get_pixmap(matrix=pymupdf.Matrix(0.8, 0.8)).samples
            b = expected[index].get_pixmap(matrix=pymupdf.Matrix(0.8, 0.8)).samples
            assert a == b, f'ZIP render khác PDF bàn giao tại trang {index+1}'
    log = (smoke / 'build/main.log').read_text(encoding='utf-8', errors='replace')
    for issue in ['Overfull', 'undefined references', 'Missing character:', 'LaTeX Font Warning', 'LaTeX Error']:
        assert issue not in log, issue
    report = dict(status='passed', compiler='pdfLaTeX', main_document='main.tex',
                  zip=archive_path.name, zip_sha256=sha(archive_path), files=len(files),
                  pdf=destination.name, pdf_sha256=sha(destination), pages=validation['pages'],
                  zip_crc_passed=True, independent_zip_compile_passed=True,
                  extracted_pdf_text_and_render_identical=True, self_contained_resources=True,
                  raw_oulad_oof_and_notebooks_excluded=True, old_files_unchanged=len(manifest['protected_sources_sha256']))
    (ROOT / 'output/package_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
