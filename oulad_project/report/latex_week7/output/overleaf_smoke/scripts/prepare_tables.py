"""Sinh bảng/macro và hình từ kết quả tuần 7 đã lưu; không huấn luyện mô hình."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
os.environ['MPLCONFIGDIR'] = str(PROJECT / 'tmp' / 'week7_report_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

METRICS = ['f1_risk', 'recall_risk', 'precision_risk', 'macro_f1', 'balanced_accuracy', 'average_precision']
MODELS = ['XGBoost', 'LightGBM']
SHORT = {'XGBoost': 'xgb', 'LightGBM': 'lgb'}
NUMBERS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(key, value, decimals=4, integer=False, signed=False, provenance=''):
    value = float(value)
    display = (f'{int(round(value)):,}'.replace(',', '.') if integer else
               format(value, ('+' if signed else '') + f'.{decimals}f').replace('.', ','))
    NUMBERS[key] = dict(value=value, decimals=decimals, integer=integer, signed=signed,
                        display=display, provenance=provenance)
    return r'\Result{' + key + '}'


def table(name, caption, label, header, rows, columns, note):
    text = (r'\ReportTableStart{' + caption + '}{' + label + '}\n'
            + r'\begin{tabularx}{\linewidth}{' + columns + '}\n'
            + r'\toprule\tableheadrow ' + ' & '.join(header) + r'\\\midrule' + '\n'
            + '\n'.join(' & '.join(row) + r'\\' for row in rows)
            + '\n' + r'\bottomrule' + '\n' + r'\end{tabularx}' + '\n'
            + r'\par\vspace{3pt}{\footnotesize ' + note + '}\n'
            + r'\ReportTableEnd\FloatBarrier' + '\n')
    (ROOT / 'tables' / f'{name}.tex').write_text(text, encoding='utf-8')


def main():
    NUMBERS.clear()
    for folder in ['data', 'tables', 'figures', 'output']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    source = PROJECT / 'report' / 'tables'
    manifest = json.loads((source / '7_binary_experiment_manifest.json').read_text(encoding='utf-8'))
    assert manifest['n_fits'] == 50 and manifest['n_input_features'] == 23 and manifest['threshold'] == 0.5
    assert manifest['checks']['passed'] and manifest['test_csv_parsed'] is False
    files = ['7_4_binary_cv_folds.csv', '7_5_binary_metrics_summary.csv',
             '7_5_binary_pooled_oof_metrics.csv', '7_6_paired_fold_deltas.csv',
             '7_6_xgb_lgbm_comparison.csv', '7_2_binary_label_distribution.csv',
             '7_2_train_audit.csv', '7_binary_experiment_manifest.json', '7_binary_validation.json',
             '5_4_1_logistic_metrics_summary.csv', '6_4_model_comparison.csv']
    for name in files:
        shutil.copyfile(source / name, ROOT / 'data' / name)
    read = lambda name: pd.read_csv(ROOT / 'data' / name)
    summary = read('7_5_binary_metrics_summary.csv').set_index(['prediction_week', 'model'])
    folds = read('7_4_binary_cv_folds.csv')
    delta = read('7_6_xgb_lgbm_comparison.csv').set_index('prediction_week')
    paired = read('7_6_paired_fold_deltas.csv')
    pooled = read('7_5_binary_pooled_oof_metrics.csv').set_index(['prediction_week', 'model'])
    population = read('7_2_binary_label_distribution.csv')
    assert len(folds) == 50 and len(summary) == 10 and len(paired) == 25

    def metric(week, model, metric, stat='mean'):
        key = f'{SHORT[model]}-{week}-{metric}-{stat}'
        return number(key, summary.loc[(week, model), f'{metric}_{stat}'],
                      provenance=f'7_5_binary_metrics_summary.csv; {week}/{model}; {metric}_{stat}')

    def mean_std(week, model, m):
        return '$' + metric(week, model, m) + r' \pm ' + metric(week, model, m, 'std') + '$'

    rows = []
    for week in [4, 8, 12, 16, 24]:
        for model in MODELS:
            rows.append([str(week), model] + [mean_std(week, model, m) for m in METRICS[:3]])
    table('risk_performance', 'Kết quả nhóm Risk: trung bình $\\pm$ ĐLC mẫu của năm fold', 'risk',
          ['Tuần', 'Mô hình', 'F1 Risk', 'Recall Risk', 'Precision Risk'], rows,
          r'@{}C{0.06\linewidth}C{0.16\linewidth}*{3}{>{\centering\arraybackslash}X}@{}',
          'Chỉ số trên thang 0--1; ngưỡng cảnh báo 0,5. ĐLC được tính với mẫu số $n-1$, $n=5$.')
    rows = [[str(week), model] + [mean_std(week, model, m) for m in METRICS[3:]]
            for week in [4, 8, 12, 16, 24] for model in MODELS]
    table('overall_performance', 'Hiệu năng hai nhóm và khả năng xếp hạng nguy cơ', 'overall',
          ['Tuần', 'Mô hình', 'Macro-F1', r'\makecell{Balanced\\Accuracy}', 'AP'], rows,
          r'@{}C{0.06\linewidth}C{0.16\linewidth}*{3}{>{\centering\arraybackslash}X}@{}',
          'Trung bình $\\pm$ ĐLC mẫu trên năm fold; tất cả chỉ số trên thang 0--1. AP sử dụng xác suất Risk.')
    pop_rows = []
    for week in [4, 8, 12, 16, 24]:
        risk = population[(population.prediction_week == week) & (population.binary_target == 1)].iloc[0]
        total = number(f'population-{week}', risk.n_rows, integer=True, provenance='7_2_binary_label_distribution.csv')
        count = number(f'risk-support-{week}', risk['count'], integer=True, provenance='7_2_binary_label_distribution.csv')
        pct = number(f'risk-pct-{week}', risk.proportion * 100, decimals=2, provenance='Risk count / n_rows * 100')
        pop_rows.append([str(week), total, count, pct + r'\%'])
    table('population', 'Quy mô đoàn hệ Train tại các mốc dự đoán', 'population',
          ['Tuần', 'Tổng lượt học', 'Lượt học Risk', 'Tỷ lệ Risk'], pop_rows,
          r'@{}C{0.12\linewidth}*{3}{>{\centering\arraybackslash}X}@{}',
          'Mỗi quan sát là một lượt học; một sinh viên có thể có nhiều lượt học. Chỉ xét người còn đăng ký tại mốc.')
    delta_rows = []
    for week in [4, 8, 12, 16, 24]:
        cells = [str(week)]
        for m in METRICS[:3]:
            mean = number(f'delta-{week}-{m}', delta.loc[week, f'{m}_mean'], signed=True,
                          provenance=f'7_6_xgb_lgbm_comparison.csv; {week}; {m}_mean')
            std = number(f'delta-{week}-{m}-std', delta.loc[week, f'{m}_std'],
                         provenance=f'7_6_xgb_lgbm_comparison.csv; {week}; {m}_std')
            cells.append('$' + mean + r' \pm ' + std + '$')
        wins = int(paired[(paired.prediction_week == week)].f1_risk.gt(1e-12).sum())
        cells.append(number(f'wins-f1-{week}', wins, integer=True, provenance='paired fold delta > 0') + '/5')
        delta_rows.append(cells)
    table('paired_delta', 'Chênh lệch ghép cặp: LightGBM trừ XGBoost trên cùng fold', 'delta',
          ['Tuần', r'$\Delta$ F1 Risk', r'$\Delta$ Recall Risk', r'$\Delta$ Precision Risk', r'\makecell{Số fold tăng\\F1 Risk}'],
          delta_rows, r'@{}C{0.05\linewidth}*{3}{>{\centering\arraybackslash}X}C{0.12\linewidth}@{}',
          'Chênh lệch trên thang 0--1, báo cáo TB $\\pm$ ĐLC mẫu của năm cặp; không phải khoảng tin cậy.')
    cm_rows = []
    for model in MODELS:
        part = pooled.loc[(8, model)]
        cells = [model]
        for field in ['tn', 'fp', 'fn', 'tp']:
            cells.append(number(f'cm-{SHORT[model]}-8-{field}', part[field], integer=True,
                                provenance=f'7_5_binary_pooled_oof_metrics.csv; 8/{model}; {field}'))
        cm_rows.append(cells)
    table('confusion', 'Số đếm ma trận nhầm lẫn tuần 8 trên OOF gộp', 'confusion',
          ['Mô hình', 'TN', 'FP', 'FN', 'TP'], cm_rows,
          r'@{}C{0.20\linewidth}*{4}{>{\centering\arraybackslash}X}@{}',
          'Lớp dương là Risk. TN/FP thuộc Non-risk thực tế; FN/TP thuộc Risk thực tế. Không phải trung bình fold.')

    # Giá trị dùng trong phần nhận xét, tất cả truy vết được tới nguồn cụ thể.
    for week in [4, 8, 12, 16, 24]:
        for model in MODELS:
            for m in METRICS:
                metric(week, model, m)
            for field in ['tp', 'fn', 'fp', 'tn']:
                number(f'cm-{SHORT[model]}-{week}-{field}', pooled.loc[(week, model), field], integer=True,
                       provenance=f'7_5_binary_pooled_oof_metrics.csv; {week}/{model}; {field}')
        for field in ['tp', 'fp']:
            value = pooled.loc[(week, 'LightGBM'), field] - pooled.loc[(week, 'XGBoost'), field]
            number(f'net-{field}-{week}', value, integer=True,
                   provenance=f'pooled OOF count LightGBM minus XGBoost; week {week}; {field}')
        for m in ['macro_f1', 'balanced_accuracy', 'f1_risk', 'recall_risk']:
            number(f'delta-{week}-{m}', delta.loc[week, f'{m}_mean'], signed=True,
                   provenance=f'7_6_xgb_lgbm_comparison.csv; {week}; {m}_mean')
    for week in [4, 8]:
        for model in MODELS:
            row = pooled.loc[(week, model)]
            for label, value in [('fnr', row.fn / (row.fn + row.tp)), ('fpr', row.fp / (row.fp + row.tn)),
                                 ('pooled-recall', row.tp / (row.tp + row.fn)),
                                 ('pooled-precision', row.tp / (row.tp + row.fp))]:
                number(f'{SHORT[model]}-{week}-{label}-pct', value * 100, decimals=2,
                       provenance=f'counts from pooled OOF; week {week}/{model}; {label} * 100')
            number(f'alerts-{SHORT[model]}-{week}', row.tp + row.fp, integer=True, provenance='TP + FP (pooled OOF)')
    for metric_name in ['f1_risk', 'recall_risk', 'macro_f1']:
        for week in [4, 8]:
            wins = (paired.loc[paired.prediction_week.eq(week), metric_name] > 1e-12).sum()
            number(f'wins-{metric_name}-{week}', wins, integer=True, provenance='positive paired fold deltas')
    number('n-fits', manifest['n_fits'], integer=True, provenance='7_binary_experiment_manifest.json')
    number('n-oof', manifest['checks']['n_oof'], integer=True, provenance='7_binary_experiment_manifest.json')
    for model in MODELS:
        part = summary.xs(model, level='model')
        for mode in ['min', 'max']:
            number(f'{SHORT[model]}-f1-std-{mode}', getattr(part.f1_risk_std, mode)(),
                   provenance=f'{mode}(f1_risk_std); {model}; 5 weeks')
    old_lr = read('5_4_1_logistic_metrics_summary.csv').query('week == 4 and feature_set == 23').iloc[0]
    old_rf = read('6_4_model_comparison.csv').query("week == 4 and feature_set == 23 and model == 'Random Forest'").iloc[0]
    for short, row in [('lr', old_lr), ('rf', old_rf)]:
        number(f'legacy-{short}-withdrawn-pct', row.recall_Withdrawn_mean * 100, decimals=2,
               provenance=f'week 5/6 summary; {short}; 23 features; week 4; recall_Withdrawn_mean * 100')
    numbers = r'\newcommand{\Result}[1]{\csname result@#1\endcsname}' + '\n'
    for key, value in sorted(NUMBERS.items()):
        numbers += r'\expandafter\def\csname result@' + key + r'\endcsname{' + value['display'].replace(',', '{,}') + '}\n'
    (ROOT / 'tables/numbers.tex').write_text(numbers, encoding='utf-8')
    (ROOT / 'data/report_numbers.json').write_text(json.dumps(NUMBERS, ensure_ascii=False, indent=2), encoding='utf-8')
    plot_figures(summary, source)
    print(f'Prepared 5 tables, {len(NUMBERS)} numeric macros, 4 figures. Models retrained: 0.')


def plot_figures(summary, source):
    colors = {'XGBoost': '#2563a6', 'LightGBM': '#c15b25'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for ax, m, label in zip(axes, ['f1_risk', 'macro_f1'], ['F1 Risk', 'Macro-F1']):
        for model in MODELS:
            p = summary.xs(model, level='model').sort_index()
            ax.errorbar(p.index, p[f'{m}_mean'], yerr=p[f'{m}_std'], color=colors[model], marker='o', capsize=3, label=model)
        ax.set(xlabel='Tuần dự đoán', ylabel=label, xticks=[4, 8, 12, 16, 24])
        ax.grid(alpha=0.2)
        ax.legend(loc='upper left')
    fig.savefig(ROOT / 'figures/hinh_1.png', dpi=200)
    plt.close(fig)
    for original, alias in [('7_5_risk_recall_precision.png', 'hinh_2.png'),
                             ('7_5_confusion_matrices.png', 'hinh_3.png')]:
        shutil.copyfile(PROJECT / 'report/figures' / original, ROOT / 'figures' / alias)
    # Chỉ vẽ đường PR từ OOF đã lưu; không chọn ngưỡng hoặc fit lại mô hình.
    oof = pd.read_csv(source / '7_4_binary_oof_predictions.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, week in zip(axes, [4, 8]):
        prevalence = None
        for model in MODELS:
            part = oof[oof.prediction_week.eq(week) & oof.model.eq(model)]
            precision, recall, _ = precision_recall_curve(part.y_true, part.risk_probability)
            ap = average_precision_score(part.y_true, part.risk_probability)
            ax.step(recall, precision, where='post', color=colors[model], label=f'{model} (AP={ap:.4f})')
            at_threshold = part.risk_probability.ge(0.5)
            tp = int((at_threshold & part.y_true.eq(1)).sum())
            operating_recall = tp / part.y_true.sum()
            operating_precision = tp / at_threshold.sum()
            ax.scatter([operating_recall], [operating_precision], color=colors[model], marker='o', s=32, zorder=5)
            prevalence = part.y_true.mean()
        ax.axhline(prevalence, color='#777777', linestyle='--', linewidth=1, label=f'Tỷ lệ Risk={prevalence:.4f}')
        ax.set(title=f'Tuần {week}', xlabel='Recall Risk', ylabel='Precision Risk', xlim=(0, 1), ylim=(0, 1.03))
        ax.grid(alpha=0.2)
        ax.legend(loc='lower left', fontsize=9)
    fig.savefig(ROOT / 'figures/hinh_4.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
