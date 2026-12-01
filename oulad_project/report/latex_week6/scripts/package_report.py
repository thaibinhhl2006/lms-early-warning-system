"""Đóng gói nguồn tự chứa cho Overleaf; giữ nguyên cơ chế bàn giao tuần 5."""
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
    validation = json.loads((ROOT/'output/validation.json').read_text(encoding='utf-8'))
    assert validation['status'] == validation['visual_review'] == 'passed'
    pdf = ROOT/'output/OULAD_Week6_Report.pdf'
    assert sha(pdf) == validation['pdf_sha256']
    destination = REPORT/'OULAD_Week6_Report.pdf'
    shutil.copy2(pdf,destination)
    files = sorted(p for p in ROOT.rglob('*') if p.is_file() and
        'output' not in p.relative_to(ROOT).parts and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.zip'])
    archive_path = REPORT/'OULAD_Week6_pdfLaTeX_Overleaf.zip'
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path,path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert all(name in names for name in ['main.tex','preamble.tex','sections/cover.tex'])
        assert 'sections/appendix.tex' not in names
        assert not any('oof_predictions' in name or 'data/raw/' in name or name.endswith('.ipynb') for name in names)
        for path in files:
            assert hashlib.sha256(archive.read(path.relative_to(ROOT).as_posix())).hexdigest() == sha(path)
    result = dict(status='passed',zip=archive_path.name,zip_sha256=sha(archive_path),files=len(files),
        pdf=destination.name,pdf_sha256=sha(destination),main_document='main.tex',compiler='pdfLaTeX',
        self_contained_resources=True,raw_oulad_and_notebooks_excluded=True,
        appendix_excluded=True,temporary_build_outputs_excluded=True)
    (ROOT/'output/package_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
