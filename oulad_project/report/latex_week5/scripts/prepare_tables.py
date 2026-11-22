"""Sinh bảng và mọi số liệu trong văn bản từ CSV đóng kèm; chỉ dùng Python chuẩn."""
from pathlib import Path
import csv
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
WEEKS = [4, 8, 12, 16, 24]
LABELS = ['Pass', 'Withdrawn', 'Fail', 'Distinction']


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def value(row, col):
    return float(row[col])


def vn(number, decimals=4):
    return f'{number:.{decimals}f}'.replace('.', ',')


def integer(number):
    return f'{int(number):,}'.replace(',', '.')


def pm(row, metric, scale=1, decimals=4):
    mean = vn(scale * value(row, metric + '_mean'), decimals).replace(',', '{,}')
    std = vn(scale * value(row, metric + '_std'), decimals).replace(',', '{,}')
    return f'${mean} \\pm {std}$'


def table(name, caption, label, spec, header, rows, tail=''):
    start = 'ReportTableStartHere' if name == 'recall' else 'ReportTableStart'
    lines = [f'\\{start}{{{caption}}}{{{label}}}',
             f'\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}',
             '\\toprule\\tableheadrow ' + ' & '.join(header) + r'\\\midrule']
    lines += [' & '.join(map(str, row)) + r'\\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabularx}\ReportTableEnd']
    if tail:
        lines.append(tail)
    (TABLES / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    summary = read('5_4_1_logistic_metrics_summary.csv')
    baseline = read('5_4_2_dummy_summary.csv')
    folds = read('5_3_3_logistic_cv_folds.csv')
    delta = read('5_5_2_feature_set_delta.csv')
    paired = read('5_5_2_paired_fold_delta.csv')
    confusion = read('5_4_3_confusion_counts.csv')
    population = read('5_4_4_train_population.csv')
    changes = read('5_5_2_oof_decision_changes.csv')
    manifest = json.loads((DATA / '5_3_1_experiment_manifest.json').read_text(encoding='utf-8'))
    validation = json.loads((DATA / '5_6_validation.json').read_text(encoding='utf-8'))
    assert len(summary) == len(baseline) == 10 and len(folds) == 50 and len(paired) == 25
    assert manifest['n_logistic_fits'] == 50 and manifest['n_warnings'] == 0
    assert not manifest['test_used_for_fit_or_evaluation']
    lookup = {(int(r['week']), r['feature_set']): r for r in summary}
    dummy = {(int(r['week']), r['strategy']): r for r in baseline}
    diff = {int(r['week']): r for r in delta}
    cm = {(int(r['week']), r['feature_set'], r['y_true']): r for r in confusion}
    n_train = {int(r['week']): int(r['n_train']) for r in population}
    decisions = {int(r['week']): r for r in changes}
    for week in WEEKS:
        for fs in ['23', '20']:
            group = [r for r in folds if int(r['week']) == week and r['feature_set'] == fs]
            assert len(group) == 5 and {int(r['fold']) for r in group} == set(range(1, 6))
            assert sum(int(r['n_val']) for r in group) == n_train[week]
            for metric in ['f1_macro', 'balanced_accuracy', 'accuracy']:
                samples = [value(r, metric) for r in group]
                assert math.isclose(statistics.mean(samples), value(lookup[week, fs], metric + '_mean'), abs_tol=1e-12)
                assert math.isclose(statistics.stdev(samples), value(lookup[week, fs], metric + '_std'), abs_tol=1e-12)
        gap = value(lookup[week, '20'], 'f1_macro_mean') - value(lookup[week, '23'], 'f1_macro_mean')
        assert math.isclose(gap, value(diff[week], 'delta_f1_macro_mean'), abs_tol=1e-12)
    rows = []
    for week in WEEKS:
        for fs in ['23', '20']:
            s = lookup[week, fs]
            rows.append([week, fs, pm(s, 'f1_macro'), pm(s, 'balanced_accuracy'), pm(s, 'accuracy', 100, 2)])
    table('performance', 'Hiệu năng Logistic Regression: trung bình $\\pm$ ĐLC mẫu qua năm fold',
          'hieunang', '@{}C{0.07\\linewidth}C{0.08\\linewidth}*{3}{>{\\centering\\arraybackslash}X}@{}',
          ['Tuần', 'Bộ', 'Macro-F1', '\\makecell{Balanced\\\\Accuracy}', '\\makecell{Accuracy\\\\(\\%)}'], rows,
          '\\par{\\footnotesize Macro-F1 và Balanced Accuracy trên thang 0--1; Accuracy trên thang phần trăm. Mỗi dòng tổng hợp năm fold thẩm định của cùng mốc và cùng bộ.}')
    rows = []
    for week in WEEKS:
        for fs in ['23', '20']:
            s = lookup[week, fs]
            rows.append([week, fs] + [vn(100 * value(s, f'recall_{lab}_mean'), 2) for lab in LABELS])
    table('recall', 'Recall từng lớp tại năm mốc: trung bình năm fold, đơn vị phần trăm', 'recall',
          '@{}C{0.07\\linewidth}C{0.08\\linewidth}*{4}{>{\\centering\\arraybackslash}X}@{}',
          ['Tuần', 'Bộ'] + LABELS, rows)
    rows = []
    for week in WEEKS:
        d = diff[week]
        mean = vn(value(d, 'delta_f1_macro_mean')).replace(',', '{,}')
        std = vn(value(d, 'delta_f1_macro_std')).replace(',', '{,}')
        rows.append([week, f'${mean} \\pm {std}$',
                     '[' + vn(value(d, 'delta_f1_macro_min')) + '; ' + vn(value(d, 'delta_f1_macro_max')) + ']',
                     f'{int(d["negative_folds"])}/5', f'{int(d["positive_folds"])}/5'])
    table('delta', 'Chênh lệch ghép cặp Macro-F1: bộ 20 trừ bộ 23', 'delta',
          '@{}C{0.07\\linewidth}Y p{0.25\\linewidth}C{0.12\\linewidth}C{0.12\\linewidth}@{}',
          ['Tuần', '$\\Delta$ TB $\\pm$ ĐLC', '\\makecell{Min; max\\\\giữa các fold}',
           '\\makecell{Fold\\\\bộ 23\\\\cao hơn}', '\\makecell{Fold\\\\bộ 20\\\\cao hơn}'], rows)
    paired_index = {(int(r['week']), int(r['fold'])): r for r in paired}
    rows = [[week] + [vn(value(paired_index[week, k], 'delta_f1_macro')) for k in range(1, 6)] for week in WEEKS]
    table('fold_delta', 'Chênh lệch Macro-F1 của từng cặp fold (bộ 20 trừ bộ 23)', 'fold-delta',
          '@{}l*{5}{>{\\centering\\arraybackslash}X}@{}', ['Tuần'] + [f'Fold {k}' for k in range(1, 6)], rows)

    numbers = {}

    def num(name, number, dp=4, is_integer=False):
        numbers[name] = dict(value=float(number), display=integer(number) if is_integer else vn(number, dp), decimals=dp)

    for name, week, fs, metric, scale, dp in [
        ('FStartFull',4,'23','f1_macro',1,4), ('FEndFull',24,'23','f1_macro',1,4),
        ('FStartReduced',4,'20','f1_macro',1,4), ('FEndReduced',24,'20','f1_macro',1,4),
        ('BAStartFull',4,'23','balanced_accuracy',1,4), ('BAEndFull',24,'23','balanced_accuracy',1,4),
        ('AccStartFull',4,'23','accuracy',100,2), ('AccEndFull',24,'23','accuracy',100,2),
        ('FWeekEightFull',8,'23','f1_macro',1,4),
        ('RecallPassStartFull',4,'23','recall_Pass',100,2), ('RecallPassEndFull',24,'23','recall_Pass',100,2),
        ('RecallFailStartFull',4,'23','recall_Fail',100,2), ('RecallFailEndFull',24,'23','recall_Fail',100,2),
        ('RecallWithdrawnStartFull',4,'23','recall_Withdrawn',100,2),
        ('RecallFailEightFull',8,'23','recall_Fail',100,2), ('RecallFailEightReduced',8,'20','recall_Fail',100,2),
        ('RecallWithdrawnEightFull',8,'23','recall_Withdrawn',100,2),
        ('RecallWithdrawnEightReduced',8,'20','recall_Withdrawn',100,2),
        ('PrecisionWithdrawnEightFull',8,'23','precision_Withdrawn',100,2),
        ('FOneWithdrawnEightFull',8,'23','f1_Withdrawn',1,4),
    ]:
        num(name, scale * value(lookup[week, fs], metric + '_mean'), dp)
    for name, metric, scale, dp in [
        ('DummyWeekEightST','f1_macro',1,4), ('DummyRecallWithdrawnEight','recall_Withdrawn',100,2),
        ('DummyPrecisionWithdrawnEight','precision_Withdrawn',100,2),
        ('DummyFOneWithdrawnEight','f1_Withdrawn',1,4),
    ]:
        num(name, scale * value(dummy[8, 'stratified'], metric + '_mean'), dp)
    for name, strategy in [('MF','most_frequent'), ('ST','stratified')]:
        values = [value(dummy[w,strategy], 'f1_macro_mean') for w in WEEKS]
        num('Dummy' + name + 'Min', min(values)); num('Dummy' + name + 'Max', max(values))
        gains = [value(lookup[w,fs], 'f1_macro_mean') - value(dummy[w,strategy], 'f1_macro_mean')
                 for w in WEEKS for fs in ['23','20']]
        num('Gain' + name + 'Min', min(gains)); num('Gain' + name + 'Max', max(gains))
    for fs, label in [('23','Full'),('20','Reduced')]:
        num('GainEight' + label + 'ST', value(lookup[8,fs], 'f1_macro_mean') - value(dummy[8,'stratified'], 'f1_macro_mean'))
    for name, label, predicted in [('CMWithdrawnToPass','Withdrawn','Pass'),
                                   ('CMWithdrawnToFail','Withdrawn','Fail'),
                                   ('CMWithdrawnCorrect','Withdrawn','Withdrawn'),
                                   ('CMFailToPass','Fail','Pass'),('CMFailCorrect','Fail','Fail'),
                                   ('CMDistToPass','Distinction','Pass')]:
        row = cm[8,'23',label]
        num(name, 100 * value(row, predicted) / sum(value(row,k) for k in LABELS), 2)
    num('WithdrawnCountEnd', sum(value(cm[24,'23','Withdrawn'], k) for k in LABELS), is_integer=True)
    assert value(cm[24,'23','Withdrawn'], 'Withdrawn') == value(cm[24,'20','Withdrawn'], 'Withdrawn') == 0
    num('FStdMin', min(value(r,'f1_macro_std') for r in summary))
    num('FStdMax', max(value(r,'f1_macro_std') for r in summary))
    dist = [100 * value(r,'recall_Distinction_mean') for r in summary]
    num('RecallDistMin', min(dist), 2); num('RecallDistMax', max(dist), 2)
    loss = [-value(d,'delta_f1_macro_mean') for d in delta]
    num('DeltaLossMin', min(loss)); num('DeltaLossMax', max(loss))
    num('DeltaFour', value(diff[4],'delta_f1_macro_mean')); num('DeltaEight', value(diff[8],'delta_f1_macro_mean'))
    num('FailLossTwelve', -100 * value(diff[12],'delta_recall_Fail_mean'),2)
    num('FailLossSixteen', -100 * value(diff[16],'delta_recall_Fail_mean'),2)
    num('FailGainEight', 100 * value(diff[8],'delta_recall_Fail_mean'),2)
    num('WithdrawnGainMax', max(100 * value(r,'delta_recall_Withdrawn_mean') for r in delta),2)
    num('FoldWinsFull', sum(int(d['negative_folds']) for d in delta), is_integer=True)
    num('AgreementMin', min(value(r,'agreement_percent') for r in changes),2)
    num('AgreementMax', max(value(r,'agreement_percent') for r in changes),2)
    for name, col in [('LossEight','correct_23_wrong_20'), ('GainEight','wrong_23_correct_20')]:
        num(name, value(decisions[8], col), is_integer=True)
    num('NetLossEight', -value(decisions[8], 'net_correct_20_minus_23'), is_integer=True)
    num('IterMin', min(int(r['n_iter']) for r in folds), is_integer=True)
    num('IterMax', max(int(r['n_iter']) for r in folds), is_integer=True)
    num('PopulationStart', n_train[4], is_integer=True); num('PopulationEnd', n_train[24], is_integer=True)
    num('CheckedOOFRows', validation['checked_oof_rows'], is_integer=True)
    (TABLES / 'numbers.tex').write_text('\n'.join(
        '\\newcommand{\\' + name + '}{' + entry['display'] + '}' for name,entry in numbers.items()) + '\n', encoding='utf-8')
    (DATA / 'report_numbers.json').write_text(json.dumps(numbers, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS: tables and',len(numbers),'numeric macros generated and checked against 50 CV folds.')


if __name__ == '__main__':
    main()
