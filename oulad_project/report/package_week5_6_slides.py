"""Package only the validated presentation, notes, and reviewable sources."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'slides_week5_6'
validation = json.loads((SOURCE / 'output/pdf_validation.json').read_text(encoding='utf-8'))
manifest = json.loads((SOURCE / 'source_manifest.json').read_text(encoding='utf-8'))
assert validation['main']['pages'] == manifest['content_slides'] + 1
assert validation['speaker_notes']['pages'] > 0
assert all(not doc['warnings'] and not doc['outside_page_text'] for doc in validation.values()), validation
for name, digest in manifest['sources_sha256'].items():
    assert hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() == digest, name

slides = HERE / 'Bao_cao_tien_do_tuan_5_6.pdf'
notes = HERE / 'Ghi_chu_thuyet_trinh_tuan_5_6.pdf'
archive = HERE / 'Bao_cao_tuan_5_6_Overleaf.zip'
shutil.copy2(SOURCE / 'output/main.pdf', slides)
shutil.copy2(SOURCE / 'output/speaker_notes.pdf', notes)
files = [SOURCE / name for name in ['main.tex', 'speaker_notes.tex', 'speaker_script.json', 'README.md', 'build.ps1', 'source_manifest.json', 'template_original_main.tex']]
files += [p for sub in ['figures', 'tables', 'data'] for p in (SOURCE / sub).iterdir() if p.is_file()]
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for path in sorted(files):
        z.write(path, path.relative_to(SOURCE).as_posix())
    z.write(slides, slides.name)
    z.write(notes, notes.name)
    z.write(SOURCE / 'output/pdf_validation.json', 'verification/pdf_validation.json')
    revision_check = SOURCE / 'output/speaker_notes_revision_validation.json'
    if revision_check.exists():
        z.write(revision_check, 'verification/speaker_notes_revision_validation.json')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    names = set(z.namelist())
    assert {'main.tex', 'speaker_notes.tex', 'figures/cover_hust_white.png', 'source_manifest.json'} <= names
    assert len([n for n in names if n.startswith('figures/') and n.endswith('.pdf')]) == 9

result = {'status': 'passed', 'slides_including_cover': validation['main']['pages'], 'speaker_guide_pages': validation['speaker_notes']['pages'],
          'figures': 9, 'summary_statistic_checks': manifest['summary_statistic_checks'],
          'source_hashes_unchanged': True, 'zip_integrity': 'passed',
          'files': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in [slides, notes, archive]}}
(SOURCE / 'output/package_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
