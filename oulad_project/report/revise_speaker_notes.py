"""Keep the spoken script, Beamer notes, and printable guide synchronized."""
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'slides_week5_6'

def latex(text):
    chars = {'%': r'\%', '&': r'\&', '#': r'\#', '_': r'\_', '$': r'\$', '{': r'\{', '}': r'\}'}
    return ''.join(chars.get(c, c) for c in text)

def load_script(titles):
    script = json.loads((SOURCE / 'speaker_script.json').read_text(encoding='utf-8'))
    assert [entry['slide'] for entry in script] == list(range(1, len(titles) + 1))
    assert [entry['title'] for entry in script] == list(titles)
    return script

def spoken_text(entry):
    return entry['speech'] + ('\n\n' + entry['transition'] if entry.get('transition') else '')

def note_text(entry):
    text = latex(spoken_text(entry))
    if entry['cue']:
        text += '\n\n' + r'\textit{Chỉ hình: ' + latex(entry['cue']) + '}'
    return text

def write_guide(folder, script):
    guide = r'''\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T5]{fontenc}\usepackage[vietnamese]{babel}
\usepackage[margin=2.4cm]{geometry}\usepackage{hyperref}\usepackage{enumitem}
\usepackage{booktabs,microtype,needspace}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
\begin{center}\LARGE\textbf{Kịch bản báo cáo tuần 5--6}\end{center}
Nguyễn Thái Bình -- 202416136. GVHD: Nguyễn Thị Thu Giang.

Số slide theo chân trang, không tính bìa. Dòng nghiêng là gợi ý chỉ hình, không đọc thành lời.
Phần kết mỗi đoạn là lời dẫn sang slide tiếp theo; đọc liền với phần trình bày.

\textbf{Mạch báo cáo:} Việc đã làm $\rightarrow$ kết quả so sánh $\rightarrow$
vấn đề còn gặp $\rightarrow$ hướng làm tiếp.
'''
    for entry in script:
        guide += '\n' + r'\begin{minipage}{\linewidth}\subsection*{Slide ' + str(entry['slide']) + ': ' + latex(entry['title']) + '}\n'
        if entry['cue']:
            guide += r'{\small\textit{Chỉ hình: ' + latex(entry['cue']) + r'}}\par' + '\n'
        guide += latex(spoken_text(entry)) + '\n' + r'\end{minipage}\par\medskip' + '\n'
    guide += r'\end{document}'
    (folder / 'speaker_notes.tex').write_text(guide, encoding='utf-8')

def revise_existing():
    main = SOURCE / 'main.tex'
    original = main.read_text(encoding='utf-8')
    pattern = re.compile(r'(\\begin\{frame\}\[t\]\{([^\n]*)\}.*?\\note\{)(.*?)(\}\n\\end\{frame\})', re.S)
    matches = list(pattern.finditer(original))
    script = load_script([match.group(2) for match in matches])
    entries = iter(script)
    revised = pattern.sub(lambda m: m.group(1) + note_text(next(entries)) + m.group(4), original)
    assert len(matches) == len(script)
    # Only hidden notes change; visible slide source must remain exactly the same.
    strip_notes = lambda text: pattern.sub(lambda m: m.group(1) + m.group(4), text)
    assert strip_notes(revised) == strip_notes(original)
    main.write_text(revised, encoding='utf-8')
    write_guide(SOURCE, script)
    print(json.dumps({'notes_revised': len(script), 'spoken_words': sum(len(spoken_text(entry).split()) for entry in script), 'spoken_transitions': sum(bool(entry.get('transition')) for entry in script), 'visible_slide_source_unchanged': True}, ensure_ascii=False))

if __name__ == '__main__':
    revise_existing()
