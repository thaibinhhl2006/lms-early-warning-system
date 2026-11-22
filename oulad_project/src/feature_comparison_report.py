"""Trực quan ghép cặp 23/20 từ kết quả CV có sẵn; không fit hay chọn mô hình."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import logistic_experiment as le
import modeling_pipeline as mp


def prepare_comparison():
    tables = le.TABLE_DIR
    folds = pd.read_csv(tables / '5_3_3_logistic_cv_folds.csv', dtype={'feature_set': str})
    summary = pd.read_csv(tables / '5_4_1_logistic_metrics_summary.csv', dtype={'feature_set': str})
    oof = pd.read_csv(tables / '5_3_3_oof_predictions.csv', dtype={'feature_set': str})
    keys = ['week', 'fold']
    paired = folds[folds.feature_set == '20'].merge(
        folds[folds.feature_set == '23'], on=keys, suffixes=('_20', '_23'), validate='one_to_one')
    assert len(paired) == 25
    delta = paired[keys].copy()
    for metric in le.METRICS:
        delta[metric] = paired[f'{metric}_20'] - paired[f'{metric}_23']
    identities = ['week', 'row_index'] + mp.STUDENT_KEY + ['fold', 'y_true']
    a = oof[oof.feature_set == '23']
    b = oof[oof.feature_set == '20']
    predictions = a.merge(b, on=identities, suffixes=('_23', '_20'), validate='one_to_one')
    assert len(predictions) == len(a) == len(b)
    decisions, rows = [], []
    for week in mp.WEEKS:
        p = predictions[predictions.week == week]
        correct23, correct20 = p.y_pred_23.eq(p.y_true), p.y_pred_20.eq(p.y_true)
        same = p.y_pred_23.eq(p.y_pred_20)
        loss = int((correct23 & ~correct20).sum())
        gain = int((correct20 & ~correct23).sum())
        both_wrong_changed = int((~correct23 & ~correct20 & ~same).sum())
        assert int(same.sum()) + loss + gain + both_wrong_changed == len(p)
        pooled_delta = float(correct20.mean() - correct23.mean())
        np.testing.assert_allclose(pooled_delta, (gain - loss) / len(p), atol=1e-12)
        decisions.append(dict(week=week, n_oof=len(p), same_prediction=int(same.sum()),
                              agreement_percent=float(100 * same.mean()),
                              correct_23_wrong_20=loss, wrong_23_correct_20=gain,
                              different_predictions_both_wrong=both_wrong_changed,
                              net_correct_20_minus_23=gain - loss,
                              pooled_accuracy_delta=pooled_delta))
        s = summary[summary.week == week].set_index('feature_set')
        d = delta[delta.week == week]
        rows.append(dict(week=week, f1_23=s.loc['23', 'f1_macro_mean'],
                         f1_20=s.loc['20', 'f1_macro_mean'], delta_f1=d.f1_macro.mean(),
                         delta_f1_std=d.f1_macro.std(ddof=1),
                         folds_20_higher=int(d.f1_macro.gt(0).sum()),
                         folds_23_higher=int(d.f1_macro.lt(0).sum()),
                         delta_recall_Fail_pp=100 * d.recall_Fail.mean(),
                         delta_recall_Withdrawn_pp=100 * d.recall_Withdrawn.mean()))
    overview = pd.DataFrame(rows)
    decisions = pd.DataFrame(decisions)
    recall = delta.groupby('week')[[f'recall_{lab}' for lab in mp.LABELS]].mean() * 100
    recall.columns = mp.LABELS
    le.save_table(overview, '5_5_1_comparison_overview')
    le.save_table(decisions, '5_5_2_oof_decision_changes')
    le.save_table(recall.reset_index(), '5_5_2_recall_delta_pp')
    return dict(folds=folds, summary=summary, delta=delta, overview=overview,
                decisions=decisions, recall=recall)


def plot_fold_delta(data):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(mp.WEEKS))
    ax.axhline(0, color='#555555', linewidth=1.2)
    for i, week in enumerate(mp.WEEKS):
        d = data['delta'][data['delta'].week == week].sort_values('fold')
        offsets = np.linspace(-0.16, 0.16, mp.N_FOLDS)
        for k, (_, row) in enumerate(d.iterrows()):
            ax.scatter(i + offsets[k], row.f1_macro, color=le.COLORS['20'] if row.f1_macro > 0
                       else le.COLORS['23'], s=42, alpha=0.8, zorder=3,
                       label='Chênh lệch từng fold' if i == 0 and k == 0 else None)
        mean, std = d.f1_macro.mean(), d.f1_macro.std(ddof=1)
        ax.errorbar(i, mean, yerr=std, fmt='D', color='#202020', capsize=6, markersize=6,
                    linewidth=1.5, zorder=4, label='Trung bình ± ĐLC ghép cặp' if i == 0 else None)
        ax.annotate(f'{mean:+.4f}', (i, mean - std), xytext=(0, -17),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.set(xticks=positions, xticklabels=mp.WEEKS, xlabel='Mốc dự đoán (tuần)',
           ylabel='Δ Macro-F1 = bộ 20 − bộ 23',
           title='Giảm 23 → 20 đặc trưng: mức thay đổi và độ ổn định giữa các fold')
    lower, upper = ax.get_ylim()
    ax.set_ylim(lower - 0.001, upper + 0.001)
    ax.text(0.99, 0.97, 'Trên 0: bộ 20 cao hơn\nDưới 0: bộ 23 cao hơn',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='#dddddd', alpha=0.9))
    ax.legend(loc='lower right', fontsize=8)
    fig.text(0.5, 0.01, 'Mỗi chấm = cùng một fold của hai bộ. ĐLC không phải khoảng tin cậy hay kiểm định ý nghĩa.',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    le.save_figure(fig, '5_5_2_paired_macro_f1_delta')
    return fig


def delta_comment(data):
    d = data['overview']
    all_lower = d.loc[d.folds_23_higher == 5, 'week'].astype(int).tolist()
    return (f'Δ Macro-F1 trung bình từ {d.delta_f1.min():+.4f} đến {d.delta_f1.max():+.4f}; '
            f'bộ 23 cao hơn trung bình ở {int(d.delta_f1.lt(0).sum())}/5 mốc. '
            f'Các tuần {", ".join(map(str, all_lower))} có cả 5 fold nghiêng về bộ 23. '
            'Tuần 8 và 12 có chênh lệch đổi dấu giữa fold. Độ chênh nhỏ không chứng minh '
            'tương đương; việc một thanh ĐLC cắt 0 cũng không phải kiểm định ý nghĩa thống kê.')


def plot_recall_delta(data):
    matrix = data['recall'].loc[mp.WEEKS, mp.LABELS]
    bound = max(float(np.abs(matrix.to_numpy()).max()), 0.01)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    im = ax.imshow(matrix, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    for i in range(len(mp.WEEKS)):
        for j in range(len(mp.LABELS)):
            v = matrix.iloc[i, j]
            ax.text(j, i, f'{v:+.2f}', ha='center', va='center',
                    color='white' if abs(v) > 0.6 * bound else '#222222')
    ax.set(xticks=range(4), xticklabels=mp.LABELS, yticks=range(5), yticklabels=mp.WEEKS,
           xlabel='Lớp kết quả', ylabel='Mốc dự đoán (tuần)',
           title='Thay đổi Recall theo lớp khi giảm 23 → 20 đặc trưng')
    ax.grid(False)
    fig.colorbar(im, ax=ax, label='Δ Recall (20 − 23), điểm phần trăm')
    fig.text(0.5, 0.01, 'Dương: bộ 20 phát hiện lớp tốt hơn; âm: bộ 23 tốt hơn. Trung bình chênh lệch 5 fold.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    le.save_figure(fig, '5_5_2_recall_delta_heatmap')
    return fig


def recall_comment(data):
    s = data['overview']
    worst = s.loc[s.delta_recall_Fail_pp.idxmin()]
    return (f'Δ Recall Fail nằm trong [{s.delta_recall_Fail_pp.min():+.2f}; '
            f'{s.delta_recall_Fail_pp.max():+.2f}] điểm phần trăm; giảm nhiều nhất ở tuần '
            f'{int(worst.week)}. Δ Recall Withdrawn nằm trong '
            f'[{s.delta_recall_Withdrawn_pp.min():+.2f}; {s.delta_recall_Withdrawn_pp.max():+.2f}] '
            'điểm phần trăm. Đây là chênh lệch giữa hai bộ, không phải Recall tuyệt đối: '
            'tăng nhẹ ở Withdrawn chưa khắc phục mức Recall thấp đã thấy tại tuần 8.')


def plot_prediction_changes(data):
    d = data['decisions'].sort_values('week')
    fig, ax = plt.subplots(figsize=(10, 5.3))
    positions = np.arange(len(d))
    losses = d.correct_23_wrong_20.to_numpy()
    gains = d.wrong_23_correct_20.to_numpy()
    ax.barh(positions, -losses, color=le.COLORS['23'], label='Bộ 23 đúng → bộ 20 sai')
    ax.barh(positions, gains, color=le.COLORS['20'], label='Bộ 23 sai → bộ 20 đúng')
    ax.axvline(0, color='#555555', linewidth=1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{abs(value):.0f}'))
    for i, (_, row) in enumerate(d.iterrows()):
        ax.text(-row.correct_23_wrong_20 - 3, i, str(int(row.correct_23_wrong_20)),
                va='center', ha='right', fontsize=9)
        ax.text(row.wrong_23_correct_20 + 3, i, str(int(row.wrong_23_correct_20)),
                va='center', ha='left', fontsize=9)
    limit = max(losses.max(), gains.max()) * 1.2
    ax.set(xlim=(-limit, limit), yticks=positions, yticklabels=d.week.astype(int),
           ylabel='Mốc dự đoán (tuần)', xlabel='Số lượt học thay đổi trạng thái đúng/sai (OOF)',
           title='Giảm 23 → 20: bao nhiêu dự đoán đúng bị mất và bao nhiêu được sửa?')
    ax.invert_yaxis()
    ax.legend(loc='lower right', fontsize=8)
    fig.text(0.5, 0.01, 'Hai bộ dự đoán cùng các lượt học. Biểu đồ đếm đúng/sai, không thể quy đổi trực tiếp sang Macro-F1.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    le.save_figure(fig, '5_5_2_oof_prediction_changes')
    return fig


def prediction_comment(data):
    d = data['decisions']
    return (f'Hai bộ đưa ra cùng nhãn cho {d.agreement_percent.min():.2f}%–'
            f'{d.agreement_percent.max():.2f}% lượt học tùy tuần. '
            'Các thanh thể hiện những lượt chuyển từ đúng thành sai và ngược lại khi bỏ ba đặc trưng. '
            'Chênh lệch hai số đếm là thay đổi số dự đoán đúng gộp OOF, không phải thay đổi Macro-F1. '
            'Không cộng số lượt qua các tuần để diễn giải thành số sinh viên độc lập.')


def report_text(data):
    s = data['overview']
    worst = s.loc[s.delta_f1.abs().idxmax()]
    smallest = s.loc[s.delta_f1.abs().idxmin()]
    s8 = data['summary'][data['summary'].week == 8].set_index('feature_set')
    dims = data['folds'].groupby('feature_set')['n_features_transformed'].agg(['min', 'max'])
    lines = [
        '**Kết quả chính.** ' + delta_comment(data),
        '**Ảnh hưởng theo lớp.** ' + recall_comment(data),
        '**Mức thay đổi dự đoán.** ' + prediction_comment(data),
        f'**Mốc đáng chú ý.** Tuần {int(worst.week)} có |Δ Macro-F1 trung bình| lớn nhất '
        f'({worst.delta_f1:+.4f}); tuần {int(smallest.week)} có |Δ trung bình| nhỏ nhất '
        f'({smallest.delta_f1:+.4f}). '
        'Việc đánh giá tập trung vào tuần 8 đã được xác định trước giai đoạn chạy thử, '
        'không phải chọn mốc sau khi thấy kết quả thuận lợi.',
        f'**Đánh đổi độ gọn và hiệu năng.** Giảm 23 xuống 20 là giảm {100*3/23:.2f}% '
        f'số đặc trưng gốc. Trong các fold đã chạy, số cột sau biến đổi của bộ 23 là '
        f'{int(dims.loc["23","min"])}–{int(dims.loc["23","max"])}, của bộ 20 là '
        f'{int(dims.loc["20","min"])}–{int(dims.loc["20","max"])}. '
        'Bộ 20 không vượt bộ 23 về Macro-F1 trung bình ở mốc nào; dữ liệu hiện tại hỗ trợ '
        'diễn giải đây là phương án đầu vào gọn hơn đi kèm mức giảm hiệu năng đã đo được. '
        'Nếu mục tiêu là Macro-F1 cao nhất trong thí nghiệm này thì bộ 23 là lựa chọn tốt hơn. '
        'Chưa có ngưỡng suy giảm chấp nhận được được xác định trước, nên chưa thể khẳng định '
        'bộ 20 tương đương hay việc giảm chiều là miễn phí về hiệu năng.',
        f'**Khả năng cảnh báo.** Tuần 8, Recall Withdrawn của bộ 23/20 lần lượt là '
        f'{100*s8.loc["23","recall_Withdrawn_mean"]:.2f}%/'
        f'{100*s8.loc["20","recall_Withdrawn_mean"]:.2f}%; Recall Fail là '
        f'{100*s8.loc["23","recall_Fail_mean"]:.2f}%/'
        f'{100*s8.loc["20","recall_Fail_mean"]:.2f}%. '
        'Khoảng cách nhỏ giữa hai bộ không làm mất đi hạn chế chung: mô hình còn bỏ sót '
        'phần lớn Withdrawn và khoảng một nửa Fail tại mốc này.',
        '**Giải thích ba biến bị bỏ.** Hai biến click trùng thông tin gốc ở cùng mốc, '
        'nhưng sau log1p có thể tạo biểu diễn khác nhau cho mô hình tuyến tính. '
        'Cột thiếu IMD trùng cột One-Hot Unknown; giữ bản sao vẫn có thể làm thay đổi '
        'tác động hiệu dụng của phạt L2. Thông tin đơn biến thấp của gender không loại trừ '
        'mọi tác động khi kết hợp các biến. Thí nghiệm bỏ đồng thời ba biến không xác định '
        'được đóng góp riêng của từng biến; cũng chưa đánh giá công bằng theo nhóm.',
        '**Giới hạn kết luận.** Đây là so sánh ghép cặp mô tả trên năm fold cố định của Train. '
        'Bộ 20 đã được chọn bằng thông tin trên toàn Train ở tuần 4, nên CV chưa độc lập hoàn toàn '
        'với chọn đặc trưng. Các phần fit chồng lấp; ĐLC không phải khoảng tin cậy. '
        'Chưa kiểm định ý nghĩa hoặc tương đương thống kê, chưa đánh giá Test, '
        'chưa chứng minh kết quả áp dụng cho thuật toán khác. Quần thể đủ điều kiện thay đổi '
        'theo tuần, nên chỉ ghép cặp hai bộ trong cùng tuần.',
    ]
    text = '\n\n'.join(lines)
    (mp.ROOT / 'report' / '5_5_feature_comparison.md').write_text(
        '# So sánh hai bộ đặc trưng cho Logistic Regression\n\n' + text, encoding='utf-8')
    return text
