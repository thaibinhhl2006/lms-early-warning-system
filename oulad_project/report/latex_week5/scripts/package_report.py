"""Đóng gói nguồn độc lập cho Overleaf, không kèm toolchain hay tệp biên dịch tạm."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation = json.loads((ROOT / 'output' / 'validation.json').read_text(encoding='utf-8'))
    assert validation['status'] == 'passed' and validation['visual_review'] == 'passed'
    pdf = ROOT / 'output' / 'OULAD_Week5_Report.pdf'
    assert sha(pdf) == validation['pdf_sha256']
    delivery_pdf = REPORT / 'OULAD_Week5_Report.pdf'
    shutil.copy2(pdf, delivery_pdf)
    package = REPORT / 'OULAD_Week5_pdfLaTeX_Overleaf.zip'
    files = sorted(p for p in ROOT.rglob('*') if p.is_file()
                   and 'output' not in p.relative_to(ROOT).parts
                   and '__pycache__' not in p.parts and p.suffix not in ['.pyc', '.zip'])
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        assert 'main.tex' in archive.namelist() and 'preamble.tex' in archive.namelist()
        for path in files:
            assert hashlib.sha256(archive.read(path.relative_to(ROOT).as_posix())).hexdigest() == sha(path)
    result = dict(status='passed', zip=str(package), zip_sha256=sha(package), files=len(files),
                  pdf=str(delivery_pdf), pdf_sha256=sha(delivery_pdf),
                  main_document='main.tex', compiler='pdfLaTeX',
                  self_contained_resources=True, temporary_build_outputs_excluded=True)
    (ROOT / 'output' / 'package_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
