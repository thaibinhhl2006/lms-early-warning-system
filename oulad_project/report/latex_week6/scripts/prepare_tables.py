"""Sinh bảng và số liệu văn bản từ CSV đóng kèm; không huấn luyện mô hình.

Kế thừa kiểu bảng, định dạng số và macro của báo cáo tuần 5. Chỉ dùng Python chuẩn.
"""
from pathlib import Path
import csv
import json
import math
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA, TABLES = ROOT / 'data', ROOT / 'tables'
WEEKS = [4, 8, 12, 16, 24]
LABELS = ['Pass', 'Withdrawn', 'Fail', 'Distinction']
METRICS = ['f1_macro', 'balanced_accuracy', 'accuracy'] + [
    f'{metric}_{label}' for label in LABELS for metric in ['precision', 'recall', 'f1']]
MODEL_NAMES = {'Logistic Regression': 'lr', 'Random Forest': 'rf'}


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def v(row, col):
    return float(row[col])


def vn(number, dp=4, signed=False):
    return format(number, f'{"+" if signed else ""}.{dp}f').replace('.', ',')


def integer(number):
    return f'{int(number):,}'.replace(',', '.')


def pm(row, metric, signed=False):
    mean = vn(v(row, metric + '_mean'), signed=signed).replace(',', '{,}')
    std = vn(v(row, metric + '_std')).replace(',', '{,}')
    return f'${mean} \\pm {std}$'


def table(name, caption, label, spec, header, rows, note=''):
    lines = [f'\\ReportTableStart{{{caption}}}{{{label}}}',
             f'\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}',
             r'\toprule\tableheadrow ' + ' & '.join(header) + r'\\\midrule']
    lines += [' & '.join(map(str, row)) + r'\\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabularx}']
    if note:
        lines.append(r'\par\vspace{3pt}{\footnotesize ' + note + '}')
    lines += [r'\ReportTableEnd', r'\FloatBarrier']
    (TABLES / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    full = read('6_4_model_comparison.csv')
    folds = read('6_3_random_forest_cv_folds.csv')
    lr_folds = read('5_3_3_logistic_cv_folds.csv')
    model_delta = read('6_4_model_delta_summary.csv')
    feature_delta = read('6_5_feature_set_delta.csv')
    model_pairs = read('6_4_paired_model_delta.csv')
    feature_pairs = read('6_5_paired_feature_delta.csv')
    confusion = read('6_4_confusion_counts.csv')
    population = read('6_2_train_audit.csv')
    dummy = read('6_4_dummy_reference.csv')
    manifest = json.loads((DATA / '6_3_experiment_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((DATA / '6_6_validation.json').read_text(encoding='utf-8'))
    assert manifest['n_random_forest_fits'] == 50 and manifest['n_logistic_fits'] == 0
    assert manifest['test_files_opened'] == [] and validation['status'] == 'passed'
    assert len(full) == 20 and len(folds) == len(lr_folds) == len(model_pairs) == 50
    lookup = {(MODEL_NAMES[r['model']], r['feature_set'], int(r['week'])): r for r in full}
    md = {(r['feature_set'], int(r['week'])): r for r in model_delta}
    fd = {(MODEL_NAMES[r['model']], int(r['week'])): r for r in feature_delta}
    by_fold = {}
    for model, data in [('rf', folds), ('lr', lr_folds)]:
        by_fold[model] = {(int(r['week']), r['feature_set'], int(r['fold'])): r for r in data}
        for week in WEEKS:
            for fs in ['23', '20']:
                group = [by_fold[model][week, fs, fold] for fold in range(1, 6)]
                for metric in METRICS:
                    values = [v(r, metric) for r in group]
                    summary = lookup[model, fs, week]
                    assert math.isclose(v(summary, metric + '_mean'), statistics.mean(values), abs_tol=1e-12)
                    assert math.isclose(v(summary, metric + '_std'), statistics.stdev(values), abs_tol=1e-12)
    for row in model_pairs:
        k = int(row['week']), row['feature_set'], int(row['fold'])
        for metric in METRICS:
            assert math.isclose(v(row, 'delta_' + metric), v(by_fold['rf'][k], metric) - v(by_fold['lr'][k], metric), abs_tol=1e-12)
    for row in feature_pairs:
        model, week, fold = MODEL_NAMES[row['model']], int(row['week']), int(row['fold'])
        for metric in METRICS:
            assert math.isclose(v(row, 'delta_' + metric), v(by_fold[model][week, '20', fold], metric)
                                - v(by_fold[model][week, '23', fold], metric), abs_tol=1e-12)
    for rows, aggregate, grouping in [(model_pairs, model_delta, ['week', 'feature_set']),
                                       (feature_pairs, feature_delta, ['model', 'week'])]:
        for a in aggregate:
            group = [r for r in rows if all(r[k] == a[k] for k in grouping)]
            assert len(group) == 5
            for metric in METRICS:
                values = [v(r, 'delta_' + metric) for r in group]
                for stat, expected in [('mean', statistics.mean(values)), ('std', statistics.stdev(values)),
                                       ('min', min(values)), ('max', max(values))]:
                    assert math.isclose(v(a, f'delta_{metric}_{stat}'), expected, abs_tol=1e-12)

    spec = '@{}C{0.07\\linewidth}C{0.07\\linewidth}*{3}{>{\\centering\\arraybackslash}X}@{}'
    rows = []
    for week in WEEKS:
        for fs in ['23', '20']:
            s = lookup['rf', fs, week]
            rows.append([week, fs, pm(s, 'f1_macro'), pm(s, 'balanced_accuracy'), pm(s, 'accuracy')])
    table('performance', 'Kết quả Random Forest: trung bình $\\pm$ ĐLC qua năm lần kiểm định', 'hieunang',
          spec, ['Tuần', 'Bộ', 'Macro-F1', '\\makecell{Balanced\\\\Accuracy}', 'Accuracy'], rows,
          'Cột Bộ ghi số đặc trưng (23 hoặc 20). Tất cả chỉ số trên thang 0--1; ĐLC là độ lệch chuẩn mẫu.')
    rows = []
    for week in WEEKS:
        for fs in ['23', '20']:
            d = md[fs, week]
            rows.append([week, fs, vn(v(lookup['lr', fs, week], 'f1_macro_mean')),
                         vn(v(lookup['rf', fs, week], 'f1_macro_mean')),
                         pm(d, 'delta_f1_macro', True), pm(d, 'delta_balanced_accuracy', True)])
    table('comparison', 'So sánh mô hình trên cùng mốc, bộ đặc trưng và phần thẩm định', 'sosanh',
          '@{}C{0.055\\linewidth}C{0.05\\linewidth}C{0.11\\linewidth}C{0.11\\linewidth}*{2}{>{\\centering\\arraybackslash}X}@{}',
          ['Tuần', 'Bộ', '\\makecell{Macro-F1\\\\LR}', '\\makecell{Macro-F1\\\\RF}',
           '\\makecell{$\\Delta$ Macro-F1\\\\TB $\\pm$ ĐLC}', '\\makecell{$\\Delta$ Balanced Acc.\\\\TB $\\pm$ ĐLC}'], rows,
          '$\\Delta=\\mathrm{RF}-\\mathrm{LR}$; giá trị dương nghiêng về RF. '
          'Các cột LR/RF là trung bình năm lần kiểm định; ĐLC chênh lệch được tính từ các cặp đánh giá tương ứng.')
    rows = []
    for fs in ['23', '20']:
        for label in LABELS:
            for model in ['lr', 'rf']:
                s = lookup[model, fs, 8]
                rows.append([fs, label, model.upper()] + [pm(s, f'{m}_{label}') for m in ['precision', 'recall', 'f1']])
    table('per_class', 'Chỉ số theo lớp tại tuần 8: trung bình $\\pm$ ĐLC qua năm lần kiểm định', 'theolop',
          '@{}C{0.045\\linewidth}p{0.145\\linewidth}C{0.045\\linewidth}*{3}{>{\\centering\\arraybackslash}X}@{}',
          ['Bộ', 'Lớp', '\\makecell{Mô\\\\hình}', 'Precision', 'Recall', 'F1'], rows,
          'LR: Logistic Regression; RF: Random Forest. Bộ 23/20 ghi số đặc trưng; các chỉ số trên thang 0--1.')
    rows = []
    for week in WEEKS:
        a, b = fd['rf', week], fd['lr', week]
        rows.append([week, pm(a, 'delta_f1_macro', True), pm(b, 'delta_f1_macro', True),
            f'{int(a["positive_folds"])}/5', vn(100*v(a, 'delta_recall_Fail_mean'), 2, True),
            vn(100*v(a, 'delta_recall_Withdrawn_mean'), 2, True)])
    table('feature_delta', 'Ảnh hưởng của giảm từ 23 xuống 20 đặc trưng: chênh lệch ghép cặp', 'dactrung',
          '@{}C{0.055\\linewidth}*{2}{>{\\centering\\arraybackslash}X}C{0.07\\linewidth}C{0.12\\linewidth}C{0.14\\linewidth}@{}',
          ['Tuần', '\\makecell{$\\Delta$ Macro-F1 RF\\\\TB $\\pm$ ĐLC}',
           '\\makecell{$\\Delta$ Macro-F1 LR\\\\TB $\\pm$ ĐLC}', '\\makecell{RF\\\\$\\Delta>0$}',
           '\\makecell{$\\Delta R_F$ RF\\\\(điểm \\%)}', '\\makecell{$\\Delta R_W$ RF\\\\(điểm \\%)}'], rows,
          'Ở bảng này, $\\Delta=\\text{bộ 20}-\\text{bộ 23}$; dấu dương nghiêng về bộ 20. '
          'Cột RF $\\Delta>0$ ghi số lần bộ 20 đạt điểm cao hơn. $R_F$: Recall Fail; $R_W$: Recall Withdrawn. '
          'Chênh lệch Recall dùng điểm phần trăm, không phải mức tăng tương đối.')
    params = manifest['model']['parameters']
    table('configuration', 'Cấu hình Random Forest cơ sở đã sử dụng', 'cauhinh', '@{}p{0.50\\linewidth}Y@{}',
          ['Thành phần', 'Thiết lập thực tế'], [
              ['Số cây quyết định; tiêu chí phân chia', f'{params["n_estimators"]}; Gini'],
              ['Độ sâu tối đa; số mẫu tối thiểu ở lá', f'Không giới hạn; {params["min_samples_leaf"]}'],
              ['Số quan sát tối thiểu để phân chia', str(params['min_samples_split'])],
              ['Số đầu vào xét tại mỗi lần phân chia', 'Căn bậc hai số đầu vào sau biến đổi'],
              ['Lấy mẫu có hoàn lại; trọng số lớp', 'Có; không điều chỉnh trọng số lớp'],
              ['Giá trị khởi tạo ngẫu nhiên', str(params['random_state'])],
              ['Chuẩn hóa thang đo', 'Không sử dụng'],
          ], 'Giữ cùng cấu hình cho hai bộ đặc trưng và cả năm mốc dự đoán.')

    numbers = {}

    def add(key, number, dp=4, signed=False, is_int=False, provenance=''):
        numbers[key] = dict(value=float(number), decimals=dp, signed=signed, integer=is_int,
            display=integer(number) if is_int else vn(number, dp, signed), provenance=provenance)

    for (model, fs, week), row in lookup.items():
        for metric in METRICS:
            for stat in ['mean', 'std']:
                col = f'{metric}_{stat}'
                key = f'{model}-{fs}-{week}-{col}'
                add(key, v(row, col), provenance=f'6_4_model_comparison.csv; {model}/{fs}/{week}; {col}')
                add(key + '-pct', 100*v(row, col), 2, provenance=f'{key} * 100')
    for prefix, source in [('model', model_delta), ('feature', feature_delta)]:
        for row in source:
            group = row['feature_set'] if prefix == 'model' else MODEL_NAMES[row['model']]
            for col in row:
                if col.startswith('delta_'):
                    key = f'{prefix}-{group}-{row["week"]}-{col}'
                    add(key, v(row, col), signed=not col.endswith('_std'), provenance=f'{prefix} delta; {group}/{row["week"]}; {col}')
                    add(key + '-pp', 100*v(row, col), 2, signed=not col.endswith('_std'), provenance=key + ' * 100')
                    add(key + '-abs-pp', 100*abs(v(row, col)), 2, provenance='abs(' + key + ') * 100')
                elif col.endswith('_folds'):
                    add(f'{prefix}-{group}-{row["week"]}-{col}', v(row, col), is_int=True, provenance=prefix + ' delta')
    for row in population:
        for col in ['n_rows', 'n_students', 'support_Withdrawn']:
            add(f'population-{row["week"]}-{col}', v(row, col), is_int=True, provenance='6_2_train_audit.csv')
    for row in confusion:
        group = f'cm-{MODEL_NAMES[row["model"]]}-{row["feature_set"]}-{row["week"]}-{row["y_true"]}'
        total = sum(v(row, label) for label in LABELS)
        add(group + '-total', total, is_int=True, provenance='6_4_confusion_counts.csv')
        add(group + '-missed', total-v(row, row['y_true']), is_int=True, provenance='row sum minus diagonal')
        for label in LABELS:
            add(group + '-' + label, v(row, label), is_int=True, provenance='6_4_confusion_counts.csv')
            add(group + '-' + label + '-pct', 100*v(row, label)/total, 2, provenance='cell / true row support * 100')
    add('gain-macro-min', min(v(r, 'delta_f1_macro_mean') for r in model_delta), signed=True)
    add('gain-macro-max', max(v(r, 'delta_f1_macro_mean') for r in model_delta), signed=True)
    add('rf-macro-std-min', min(v(r, 'f1_macro_std') for r in full if r['model'] == 'Random Forest'))
    add('rf-macro-std-max', max(v(r, 'f1_macro_std') for r in full if r['model'] == 'Random Forest'))
    add('oof-rows', validation['checked_oof_rows'], is_int=True, provenance='6_6_validation.json')
    add('n-fits', manifest['n_random_forest_fits'], is_int=True, provenance='6_3_experiment_manifest.json')
    gaps = [v(lookup['rf', fs, week], 'f1_macro_mean') - v(d, 'f1_macro_mean')
            for week in WEEKS for fs in ['23', '20'] for d in dummy if int(d['week']) == week]
    add('dummy-min-gap', min(gaps), signed=True)
    add('rf-feature-positive-count', sum(v(r,'delta_f1_macro_mean') > 0 for r in feature_delta if r['model'] == 'Random Forest'), is_int=True)
    add('rf-feature-positive-folds', sum(int(r['positive_folds']) for r in feature_delta if r['model'] == 'Random Forest'), is_int=True)
    source = '\n'.join(p.read_text(encoding='utf-8') for p in [ROOT/'main.tex', *sorted((ROOT/'sections').glob('*.tex'))])
    used = set(re.findall(r'\\Result\{([^}]+)\}', source))
    assert used <= set(numbers), 'Thiếu số liệu: ' + str(used - set(numbers))
    numbers = {k:numbers[k] for k in sorted(used)}
    definitions = [r'\newcommand{\Result}[1]{\csname result:#1\endcsname}']
    definitions += ['\\expandafter\\def\\csname result:' + k + '\\endcsname{' + d['display'] + '}' for k,d in numbers.items()]
    (TABLES / 'numbers.tex').write_text('\n'.join(definitions) + '\n', encoding='utf-8')
    (DATA / 'report_numbers.json').write_text(json.dumps(numbers, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'PASS: 100 CV fold records checked; six data tables and {len(numbers)} prose values generated.')


if __name__ == '__main__':
    main()
