"""Build a presentation from saved experiments, without fitting or opening test data."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/slides_week5_6'
OUT.mkdir(exist_ok=True)
for sub in ['figures', 'data', 'output', 'tables']:
    (OUT / sub).mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(OUT / 'output/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

TABLES = ROOT / 'report/tables'
inputs = {}
def read(name):
    p = TABLES / (name + '.csv')
    inputs[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    shutil.copy2(p, OUT / 'data' / p.name)
    return pd.read_csv(p)

summary = read('6_4_model_comparison')
lr = read('5_3_3_logistic_cv_folds')
rf = read('6_3_random_forest_cv_folds')
dummy = read('5_4_2_dummy_summary')
delta = read('6_4_model_delta_summary')
feature_delta = read('6_5_feature_set_delta')
cm = read('6_4_confusion_counts')
population = read('6_2_train_audit')
labels = ['Pass', 'Withdrawn', 'Fail', 'Distinction']
weeks = [4, 8, 12, 16, 24]
models = ['Logistic Regression', 'Random Forest']
short = {'Logistic Regression': 'LR', 'Random Forest': 'RF'}
colors = {'Logistic Regression': '#277DA8', 'Random Forest': '#AB2639'}

# Independently verify all displayed summary statistics and paired differences.
metrics = ['f1_macro', 'balanced_accuracy', 'accuracy']
metrics += [f'{m}_{label}' for label in labels for m in ['precision', 'recall', 'f1']]
checks = 0
for model, folds in zip(models, [lr, rf]):
    assert len(folds) == 50
    assert not folds.duplicated(['week', 'feature_set', 'fold']).any()
    for row in summary[summary.model == model].itertuples():
        group = folds[(folds.week == row.week) & (folds.feature_set == row.feature_set)]
        assert len(group) == 5
        for metric in metrics:
            np.testing.assert_allclose(group[metric].mean(), getattr(row, metric + '_mean'), atol=1e-12, rtol=0)
            np.testing.assert_allclose(group[metric].std(ddof=1), getattr(row, metric + '_std'), atol=1e-12, rtol=0)
            checks += 2
paired = rf.merge(lr, on=['week', 'feature_set', 'fold'], suffixes=('_rf', '_lr'), validate='one_to_one')
assert (paired.n_val_rf == paired.n_val_lr).all()
for row in delta.itertuples():
    group = paired[(paired.week == row.week) & (paired.feature_set == row.feature_set)]
    d = group.f1_macro_rf - group.f1_macro_lr
    np.testing.assert_allclose([d.mean(), d.std(ddof=1)], [row.delta_f1_macro_mean, row.delta_f1_macro_std], atol=1e-12, rtol=0)
for model, folds in zip(models, [lr, rf]):
    pairs = folds[folds.feature_set == 20].merge(folds[folds.feature_set == 23], on=['week', 'fold'], suffixes=('_20', '_23'), validate='one_to_one')
    for row in feature_delta[feature_delta.model == model].itertuples():
        d = pairs.loc[pairs.week == row.week, 'f1_macro_20'] - pairs.loc[pairs.week == row.week, 'f1_macro_23']
        np.testing.assert_allclose([d.mean(), d.std(ddof=1)], [row.delta_f1_macro_mean, row.delta_f1_macro_std], atol=1e-12, rtol=0)
for (model, week, feature_set), group in cm.groupby(['model', 'week', 'feature_set']):
    p = population.set_index('week').loc[week]
    group = group.set_index('y_true').loc[labels]
    np.testing.assert_array_equal(group[labels].sum(axis=1).values, [p['support_' + x] for x in labels])
assert len(summary) == 20
assert (delta.delta_f1_macro_mean > 0).all()
assert (delta.delta_recall_Fail_mean < 0).all()

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 14,
    'axes.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#B1B7BD', 'axes.labelcolor': '#283B4A', 'xtick.color': '#283B4A',
    'ytick.color': '#283B4A', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})

def save(name, fig):
    fig.savefig(OUT / f'figures/{name}.pdf', bbox_inches='tight', pad_inches=0.08)
    fig.savefig(OUT / f'figures/{name}.png', dpi=180, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

def lines(ax, feature_set, metric, error=False):
    for model in models:
        d = summary[(summary.model == model) & (summary.feature_set == feature_set)].sort_values('week')
        kw = dict(color=colors[model], marker='o', lw=2.4, label=short[model])
        if error:
            ax.errorbar(d.week, d[metric + '_mean'], yerr=d[metric + '_std'], capsize=4, **kw)
        else:
            ax.plot(d.week, d[metric + '_mean'], **kw)
    ax.set_xticks(weeks)
    ax.set_xlabel('Mốc dự đoán (tuần học)')
    ax.grid(axis='y', alpha=0.18)
    ax.set_title(f'Bộ {feature_set} đặc trưng', fontweight='bold')

fig, ax = plt.subplots(figsize=(11.7, 3.5), layout='constrained')
for feature_set, style in [(23, '-'), (20, '--')]:
    d = summary[(summary.model == models[0]) & (summary.feature_set == feature_set)].sort_values('week')
    ax.errorbar(d.week, d.f1_macro_mean, yerr=d.f1_macro_std, marker='o', ls=style, lw=2.2, capsize=3, label=f'LR – bộ {feature_set}', color='#277DA8' if feature_set == 23 else '#47976A')
for strategy, name, color in [('stratified', 'Dummy: theo tỷ lệ lớp', '#7B8490'), ('most_frequent', 'Dummy: lớp đông nhất', '#DE963F')]:
    d = dummy[dummy.strategy == strategy].sort_values('week')
    ax.plot(d.week, d.f1_macro_mean, 's:', label=name, color=color, lw=2)
ax.set(xticks=weeks, xlabel='Mốc dự đoán (tuần học)', ylabel='Macro-F1', ylim=(0.12, 0.42))
ax.grid(axis='y', alpha=.18)
ax.legend(ncol=2, fontsize=11, loc='upper left')
save('01_lr_dummy', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.65), sharey=True, layout='constrained')
for ax, fs in zip(axes, [23, 20]):
    lines(ax, fs, 'f1_macro', error=True)
    ax.set_ylim(.30, .43)
    ax.legend(loc='upper left')
axes[0].set_ylabel('Macro-F1 (TB ± ĐLC)')
save('02_macro_comparison', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5), sharey=True, layout='constrained')
for ax, fs in zip(axes, [23, 20]):
    d = delta[delta.feature_set == fs].sort_values('week')
    ax.axhline(0, color='#7B8490', lw=1)
    ax.bar(np.arange(5), d.delta_f1_macro_mean, yerr=d.delta_f1_macro_std, color=colors[models[1]], alpha=.85, capsize=5, width=.6)
    ax.set(xticks=np.arange(5), xticklabels=weeks, xlabel='Mốc dự đoán (tuần học)', title=f'Bộ {fs} đặc trưng', ylim=(-.003, .031))
    ax.grid(axis='y', alpha=.18)
    for i, value in enumerate(d.delta_f1_macro_mean):
        ax.text(i, value + .001, f'+{value:.4f}', ha='center', va='bottom', fontsize=11)
axes[0].set_ylabel('ΔMacro-F1 = RF − LR')
save('03_model_delta', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5), sharey=True, layout='constrained')
for ax, model in zip(axes, models):
    d = feature_delta[feature_delta.model == model].sort_values('week')
    ax.axhline(0, color='#7B8490', lw=1)
    ax.errorbar(d.week, d.delta_f1_macro_mean, yerr=d.delta_f1_macro_std, marker='o', color=colors[model], capsize=5, lw=2.3)
    ax.set(xticks=weeks, xlabel='Mốc dự đoán (tuần học)', title=model, ylim=(-.009, .013))
    ax.grid(axis='y', alpha=.18)
axes[0].set_ylabel('ΔMacro-F1 = bộ 20 − bộ 23')
save('04_feature_delta', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5), layout='constrained')
for ax, metric, title, limits in zip(axes, ['accuracy', 'balanced_accuracy'], ['Accuracy', 'Balanced Accuracy'], [(.46, .73), (.32, .44)]):
    for model in models:
        for fs, style in [(23, '-'), (20, '--')]:
            d = summary[(summary.model == model) & (summary.feature_set == fs)].sort_values('week')
            ax.plot(d.week, d[metric + '_mean'], marker='o', ls=style, lw=2, color=colors[model], label=f'{short[model]}–{fs}')
    ax.set(xticks=weeks, xlabel='Mốc dự đoán (tuần học)', title=title, ylim=limits)
    ax.grid(axis='y', alpha=.18)
    ax.legend(ncol=2, fontsize=10)
save('05_secondary_metrics', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5), layout='constrained')
for ax, label, limits in zip(axes, ['Fail', 'Withdrawn'], [(0, .75), (0, .15)]):
    for model in models:
        for fs, style in [(23, '-'), (20, '--')]:
            d = summary[(summary.model == model) & (summary.feature_set == fs)].sort_values('week')
            ax.plot(d.week, d[f'recall_{label}_mean'], marker='o', ls=style, lw=2, color=colors[model], label=f'{short[model]}–{fs}')
    ax.set(xticks=weeks, xlabel='Mốc dự đoán (tuần học)', title=f'Recall {label}', ylim=limits)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', alpha=.18)
    ax.legend(ncol=2, fontsize=10, loc='upper right')
save('06_risk_recall', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.45), layout='constrained')
for ax, week in zip(axes, [8, 24]):
    rows = [(m, fs) for m in models for fs in [23, 20]]
    a = np.array([[summary[(summary.model == m) & (summary.feature_set == fs) & (summary.week == week)].iloc[0][f'recall_{c}_mean'] for c in labels] for m, fs in rows])
    im = ax.imshow(a, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set(xticks=range(4), xticklabels=labels, yticks=range(4), yticklabels=[f'{short[m]} – bộ {fs}' for m, fs in rows], title=f'Tuần học {week}')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{100*a[i,j]:.1f}%', ha='center', va='center', color='white' if a[i,j] > .55 else '#173B55', fontsize=13, fontweight='bold')
fig.colorbar(im, ax=axes, fraction=.025, label='Recall trung bình 5 fold')
save('07_recall_heatmap', fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 5.3), layout='constrained')
for ax, (model, fs) in zip(axes.flat, [(models[0], 23), (models[0], 20), (models[1], 23), (models[1], 20)]):
    group = cm[(cm.model == model) & (cm.feature_set == fs) & (cm.week == 8)].set_index('y_true').loc[labels]
    counts = group[labels].values.astype(int)
    norm = counts / counts.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues', aspect='auto')
    ax.set(xticks=range(4), xticklabels=labels, yticks=range(4), yticklabels=labels, title=f'{short[model]} – bộ {fs}', xlabel='Nhãn dự đoán', ylabel='Nhãn thực tế')
    ax.tick_params(labelsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{100*norm[i,j]:.1f}%\n({counts[i,j]:,})', ha='center', va='center', fontsize=10, color='white' if norm[i,j] > .55 else '#173B55')
fig.colorbar(im, ax=axes, fraction=.018, label='Tỷ lệ theo hàng (OOF gộp)')
save('08_confusion_week8', fig)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.45), layout='constrained')
axes[0].plot(population.week, population.n_rows, color='#093B64', marker='o', lw=2.5)
for row in population.itertuples():
    axes[0].annotate(f'{row.n_rows:,}', (row.week, row.n_rows), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=11)
axes[0].set(xticks=weeks, xlabel='Mốc dự đoán (tuần học)', ylabel='Số lượt học', ylim=(18000, 23300), title='Quy mô tập huấn luyện')
axes[0].grid(axis='y', alpha=.18)
base = np.zeros(5)
for label, color in zip(labels, ['#277DA8', '#DE963F', '#AB2639', '#47976A']):
    values = population['support_' + label] / population.n_rows
    axes[1].bar(np.arange(5), values, bottom=base, color=color, label=label, width=.65)
    if label == 'Withdrawn':
        for i, value in enumerate(values):
            axes[1].text(i, base[i] + value/2, f'{value:.1%}', ha='center', va='center', fontsize=10)
    base += values
axes[1].set(xticks=np.arange(5), xticklabels=weeks, xlabel='Mốc dự đoán (tuần học)', title='Thành phần bốn lớp', ylim=(0, 1))
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].legend(ncol=4, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.0))
save('09_population', fig)

template = next(Path(r'C:/Users/Admin/Downloads').glob('BÁO_CÁO_TIẾN_ĐỘ_TUẦN_3*.zip'))
with zipfile.ZipFile(template) as z:
    original = z.read('main.tex').decode('utf-8')
    preamble = original.split(r'\begin{document}')[0]
    preamble = '% Báo cáo trình bày tuần 5–6; giữ phong cách của mẫu tuần 3–4.\n' + preamble[preamble.index(r'\documentclass'):]
    preamble = preamble.replace('tuần 3 và tuần 4', 'tuần 5 và tuần 6').replace('TUẦN 3 VÀ TUẦN 4', 'TUẦN 5 VÀ TUẦN 6')
    preamble = preamble.replace('DỮ LIỆU VÀ CHUẨN BỊ MÔ HÌNH', 'THỰC NGHIỆM VÀ SO SÁNH MÔ HÌNH')
    preamble = preamble.replace('tabularx,multirow,colortbl', 'tabularx,colortbl')
    preamble = preamble.replace('Tuần 3--4', 'Tuần 5--6')
    preamble = preamble.replace('Tuần 3 ', 'Tuần 5--6 ')
    (OUT / 'figures/cover_hust_white.png').write_bytes(z.read('figures/cover_hust_white.png'))
    # Retain the supplied visual design, with standalone fallback when no HUST theme is installed.
    (OUT / 'template_original_main.tex').write_text(original, encoding='utf-8')

def value(model, fs, week, metric='f1_macro_mean'):
    return float(summary[(summary.model == model) & (summary.feature_set == fs) & (summary.week == week)].iloc[0][metric])

def number(x, digits=4):
    return f'{x:.{digits}f}'.replace('.', ',')

def chart(name, height='4.45cm'):
    return r'{\centering\includegraphics[width=\textwidth,height=' + height + r',keepaspectratio]{figures/' + name + r'.pdf}\par}\vspace{.06cm}'

frames = []
def frame(section, title, body, note, source='Bảng kết quả thực nghiệm tuần 5–6; CV 5 fold trên Train.'):
    frames.append((section, title, body, note, source))

frame('PHẦN 01: TIẾN ĐỘ VÀ THIẾT KẾ THỰC NGHIỆM', 'Tổng hợp tiến độ hoàn thành tuần 5 và tuần 6', r'''
\begin{columns}[T,onlytextwidth]
\begin{column}{.49\textwidth}
\begin{block}{TUẦN 5: LOGISTIC REGRESSION}
\begin{itemize}\setlength{\itemsep}{5pt}
\item Hoàn thành mô hình cơ sở đa lớp.
\item Hai bộ: 23 và 20 đặc trưng.
\item Năm mốc; 50 lượt huấn luyện CV.
\item So sánh với hai đối chứng Dummy.
\item Lưu dự đoán ngoài fold để phân tích lỗi.
\end{itemize}\end{block}\end{column}
\begin{column}{.49\textwidth}
\begin{block}{TUẦN 6: RANDOM FOREST}
\begin{itemize}\setlength{\itemsep}{5pt}
\item Hoàn thành RF với 200 cây.
\item Giữ nguyên dữ liệu và fold của LR.
\item Thêm 50 lượt huấn luyện CV.
\item So sánh cả bốn tổ hợp mô hình--dữ liệu.
\item Phân tích Recall và ma trận nhầm lẫn.
\end{itemize}\end{block}\end{column}
\end{columns}
\begin{alertblock}{Kết quả trọng tâm}
RF cao hơn về Macro-F1; khả năng phát hiện sinh viên nguy cơ còn hạn chế.
\end{alertblock}
''', 'Tuần 5 em xây dựng Logistic Regression và tuần 6 em triển khai Random Forest. Mỗi mô hình được đánh giá trên hai bộ đặc trưng ở năm mốc, với năm fold cho mỗi cấu hình. Tổng cộng có 100 lượt fit LR/RF; chưa tính các đối chứng. Toàn bộ kết quả trình bày là CV trên Train, chưa phải đánh giá Test.')

frame(None, 'Thiết kế so sánh: hai mô hình × hai bộ dữ liệu', r'''
\begin{center}\renewcommand{\arraystretch}{1.6}
\begin{tabular}{lcc}\toprule
 & \textbf{Bộ 23 đặc trưng} & \textbf{Bộ 20 đặc trưng}\\\midrule
\textbf{Logistic Regression (LR)} & LR--23 & LR--20\\
\textbf{Random Forest (RF)} & RF--23 & RF--20\\\bottomrule
\end{tabular}\end{center}
\begin{itemize}\setlength{\itemsep}{5pt}
\item \textbf{Năm mốc dự đoán:} tuần học 4, 8, 12, 16 và 24.
\item \textbf{Cùng một mốc:} cùng lượt học, nhãn, phân công fold và giá trị biến chung.
\item \textbf{Hai hướng so sánh:} đổi mô hình trên cùng bộ; đổi bộ trên cùng mô hình.
\item \textbf{Bốn nhãn:} Pass (đạt), Fail (không đạt), Withdrawn (rút học), Distinction (xuất sắc).
\end{itemize}
\begin{block}{Phân biệt hai loại ``tuần''}
Tuần 5--6 là tiến độ thực hiện đề tài; tuần 4--24 là mốc quan sát dữ liệu học tập.
\end{block}
''', 'Hai bộ dữ liệu đều xuất phát từ OULAD, khác số đặc trưng chứ không phải hai nguồn dữ liệu độc lập. Với mỗi mốc, thiết kế có bốn tổ hợp để cô có thể so sánh theo hàng hoặc theo cột. Em tách rõ tuần báo cáo và tuần dự đoán để tránh hiểu nhầm.', 'Manifest hai bộ đặc trưng và kiểm tra dữ liệu đầu vào tuần 6.')

frame(None, 'Hai bộ dữ liệu khác nhau ở những đặc trưng nào?', r'''
\begin{center}\renewcommand{\arraystretch}{1.35}
\begin{tabular}{p{.26\textwidth}p{.62\textwidth}}\toprule
\textbf{Bộ 23} & Thông tin cá nhân, lịch sử học, tương tác VLE và hành vi nộp bài.\\
\textbf{Bộ 20} & Giữ các nhóm trên; loại ba biến trong bảng dưới.\\\midrule
\textbf{Biến loại} & \textbf{Căn cứ sàng lọc từ tuần 4}\\
Click trung bình/ngày & Dư thừa với tổng click khi cửa sổ quan sát cố định.\\
Cờ thiếu IMD & Trùng thông tin với nhóm Unknown sau mã hóa IMD.\\
Giới tính & Mức liên quan đơn biến với nhãn thấp trong khảo sát.\\\bottomrule
\end{tabular}\end{center}
\begin{block}{Kích thước đầu vào sau biến đổi}
Bộ 23 tạo \textbf{52 cột}; bộ 20 tạo \textbf{49 cột} trong các fold thực nghiệm.
\end{block}
{\footnotesize Bộ 20 đã được chọn bằng nhãn trên toàn Train; cần kiểm chứng lại bước chọn biến trong phần fit của từng fold.}
''', 'Số 23 và 20 là số đặc trưng trước biến đổi, còn 52 và 49 là số cột mô hình thực sự nhận sau One-Hot và các bước xử lý. Danh sách loại ba biến được kế thừa, không chọn lại từ Test. Tuy vậy, bước lựa chọn đã nhìn nhãn toàn Train nên so sánh hiện tại có giới hạn về tính độc lập.', 'Báo cáo tuần 5; bảng kiểm tra ba biến bị loại và kích thước sau biến đổi.')

frame(None, 'Quy trình kiểm định và cách đọc các chỉ số', r'''
\begin{center}
\fbox{\parbox{.91\textwidth}{\centering
\textbf{Train: 5 fold phân nhóm theo sinh viên}\\[4pt]
4 fold để fit $\;\longrightarrow\;$ biến đổi $\;\longrightarrow\;$ mô hình\\[4pt]
1 fold thẩm định $\;\longrightarrow\;$ dự đoán OOF và chỉ số\\[4pt]
Lặp 5 lần; mỗi lượt học được dự đoán ngoài fold đúng một lần.
}}
\end{center}
\begin{itemize}\setlength{\itemsep}{4pt}
\item \textbf{Tiền xử lý:} điền trung vị, cờ thiếu, log1p và One-Hot; LR thêm chuẩn hóa biến số. Tham số chỉ học trên phần fit.
\item \textbf{Macro-F1:} trung bình F1 bốn lớp, mỗi lớp có trọng số bằng nhau.
\item \textbf{Balanced Accuracy:} trung bình Recall bốn lớp; \textbf{Accuracy:} tỷ lệ đúng chung.
\item \textbf{Recall lớp:} số nhận diện đúng / số thực tế thuộc lớp đó.
\end{itemize}
{\footnotesize TB $\pm$ ĐLC qua 5 fold. ĐLC là mức phân tán, không phải khoảng tin cậy. Test giữ riêng.}
''', 'Đơn vị dự đoán là lượt học, nhưng đơn vị chia nhóm là sinh viên. Vì vậy một sinh viên không xuất hiện ở cả phần fit và thẩm định trong cùng lần chạy. OOF là dự đoán của mô hình chưa học mẫu đang xét. Các chỉ số bảng lấy trung bình fold; ma trận nhầm lẫn dùng OOF gộp nên tỷ lệ có thể chênh nhẹ.')

frame('PHẦN 02: KẾT QUẢ HUẤN LUYỆN TUẦN 5–6', 'Cấu hình hai mô hình trong thực nghiệm', r'''
\begin{center}\renewcommand{\arraystretch}{1.4}
\begin{tabular}{p{.24\textwidth}p{.32\textwidth}p{.32\textwidth}}\toprule
 & \textbf{Logistic Regression} & \textbf{Random Forest}\\\midrule
Cơ chế & Phân loại đa lớp, ranh giới tuyến tính & Tổ hợp nhiều cây, học tương tác phi tuyến\\
Cấu hình & L2; $C=1$; lbfgs; tối đa 2.000 vòng lặp & 200 cây; Gini; không giới hạn độ sâu\\
Tham số bổ sung & Chuẩn hóa các biến số & Lá tối thiểu 1; tách tối thiểu 2; max features = sqrt\\
Mất cân bằng & Không trọng số lớp; không sinh mẫu & Không trọng số lớp; không sinh mẫu\\
Đánh giá & 5 fold; cùng phân công sinh viên & 5 fold; cùng phân công sinh viên\\\bottomrule
\end{tabular}\end{center}
\begin{block}{Phạm vi}
Cấu hình cơ sở cố định; chưa tối ưu siêu tham số, chưa đánh giá Test.
\end{block}
''', 'RF được dùng để khảo sát lợi ích của mô hình phi tuyến so với LR. Em giữ cấu hình thống nhất giữa các bộ và mốc; LR có chuẩn hóa phù hợp với mô hình còn RF không chuẩn hóa. Đây là so sánh các pipeline cơ sở đang có, chưa phải kết luận về mô hình tốt nhất sau tối ưu.', 'Manifest cấu hình Logistic Regression tuần 5 và Random Forest tuần 6.')

frame(None, 'Tuần 5: Logistic Regression vượt hai đối chứng Dummy', chart('01_lr_dummy', '4.15cm') + r'''
\begin{block}{Nhận xét}
Cả LR--23 và LR--20 có Macro-F1 cao hơn hai đối chứng ở mọi mốc. LR--23 cao hơn LR--20 ở cả 5 mốc.
\end{block}
''', 'Dummy lớp đông nhất luôn đoán Pass; Dummy theo tỷ lệ lớp dự đoán ngẫu nhiên theo phân phối lớp. Hai đường LR đều cao hơn hai đối chứng, cho thấy đã khai thác thông tin của đặc trưng theo Macro-F1. Không suy ra từ đây rằng LR tốt hơn ở từng lớp. Thanh sai số của LR là ĐLC qua năm fold.')

frame(None, 'So sánh trực tiếp LR và RF trên từng bộ dữ liệu', chart('02_macro_comparison', '4.2cm') + r'''
\begin{alertblock}{Kết quả}
RF đạt Macro-F1 trung bình cao hơn LR ở \textbf{10/10 trường hợp}; mức tăng từ \textbf{0,0018 đến 0,0199} điểm Macro-F1.
\end{alertblock}
''', 'Biểu đồ trái là bộ 23, phải là bộ 20; hai biểu đồ dùng cùng trục tung để so sánh trực tiếp. RF cao hơn LR ở cả năm mốc cho mỗi bộ. Đây là lợi thế trung bình; độ lệch chuẩn ở một số mốc còn chồng lấp và em chưa kiểm định ý nghĩa thống kê. Không đọc số chênh Macro-F1 như phần trăm số dự đoán đúng.')

table = r'\begin{center}\renewcommand{\arraystretch}{1.22}\begin{tabular}{ccccc}\toprule\textbf{Tuần học} & \textbf{LR--23} & \textbf{LR--20} & \textbf{RF--23} & \textbf{RF--20}\\\midrule' + '\n'
for week in weeks:
    vals = []
    best = max(value(m, fs, week) for m in models for fs in [23, 20])
    for model in models:
        for fs in [23, 20]:
            mean, sd = value(model, fs, week), value(model, fs, week, 'f1_macro_std')
            txt = number(mean) + r' $\pm$ ' + number(sd)
            vals.append(r'\textbf{' + txt + '}' if mean == best else txt)
    table += str(week) + ' & ' + ' & '.join(vals) + r'\\' + '\n'
table += r'\bottomrule\end{tabular}\end{center}'
(OUT / 'tables/macro_f1.tex').write_text(table, encoding='utf-8')
frame(None, 'Bảng tổng hợp Macro-F1: bốn tổ hợp trên năm mốc', r'\input{tables/macro_f1}' + r'''
\begin{itemize}\setlength{\itemsep}{6pt}
\item \textbf{Mốc 4:} RF--23 cao nhất trong bốn tổ hợp.
\item \textbf{Mốc 8, 12, 16, 24:} RF--20 có điểm trung bình cao nhất.
\item \textbf{Tuần học 24:} RF--20 đạt $0,4049 \pm 0,0060$.
\end{itemize}
{\footnotesize In đậm: cao nhất tại cùng mốc. TB $\pm$ ĐLC; số lượt học thay đổi giữa các mốc.}
''', 'Bảng này cho phép cô đọc con số chính xác của cả bốn tổ hợp thay vì chỉ nhìn đường biểu diễn. Em tô đậm phương án có trung bình cao nhất tại mỗi mốc. Không dùng bảng để nói tuần 24 là thời điểm cảnh báo tốt nhất vì mốc muộn vừa ít thời gian can thiệp vừa có thành phần mẫu khác.')

frame(None, 'Mức cải thiện khi đổi mô hình: RF trừ LR', chart('03_model_delta', '4.1cm') + r'''
\begin{block}{Cách đọc}
Cột dương: RF cao hơn LR. Tính chênh lệch trên \textbf{từng cặp fold}, rồi lấy TB $\pm$ ĐLC; không phải khoảng tin cậy.
\end{block}
''', 'Giữ cố định mốc, bộ đặc trưng và fold để tính RF trừ LR. Mức tăng lớn hơn ở các mốc muộn. Tại tuần 4 và 8, RF cao hơn LR ở bốn trên năm fold; tại tuần 12, 16, 24 cao hơn cả năm fold, cho mỗi bộ. Tuy vậy fold huấn luyện chồng lấp, nên không xem đây là các thực nghiệm hoàn toàn độc lập.')

frame(None, 'Tác động của rút gọn dữ liệu: bộ 20 trừ bộ 23', chart('04_feature_delta', '4.1cm') + r'''
\begin{block}{Kết luận phụ thuộc mô hình}
\textbf{LR:} bộ 23 cao hơn ở 5/5 mốc. \quad \textbf{RF:} bộ 20 cao hơn ở 4/5 mốc.\\
Lợi thế của bộ 20 chưa nhất quán trên mọi fold; cần kiểm chứng lại bước chọn biến.
\end{block}
''', 'Dấu dương nghĩa là rút còn 20 biến giúp tăng Macro-F1, dấu âm nghĩa là giảm. LR giảm ở cả năm mốc, còn RF tăng ở bốn mốc. Như vậy không thể phát biểu bộ 20 luôn tốt hơn bộ 23. Với RF, bộ 20 chỉ thắng một trong năm fold ở tuần 4, bốn trong năm ở tuần 8 và 12, ba trong năm ở tuần 16 và 24.')

frame(None, 'Accuracy và Balanced Accuracy cho thấy điều gì?', chart('05_secondary_metrics', '4.1cm') + r'''
\begin{block}{Đọc nhiều chỉ số cùng lúc}
RF cao hơn về Balanced Accuracy ở \textbf{9/10 trường hợp}; ngoại lệ là bộ 23 tại tuần 8. Accuracy cao vẫn có thể đi kèm bỏ sót lớp ít.
\end{block}
''', 'Màu thể hiện mô hình, nét liền là 23 biến và nét đứt là 20 biến. Hai biểu đồ có trục tung khác nhau vì là hai chỉ số khác nhau. Accuracy chịu tác động phân phối lớp, còn Balanced Accuracy cho mỗi lớp trọng số bằng nhau theo Recall. Ngoại lệ tuần 8 bộ 23 nhắc rằng thắng Macro-F1 không đồng nghĩa thắng mọi chỉ số.')

frame('PHẦN 03: TRỰC QUAN HÓA THEO LỚP VÀ PHÂN TÍCH LỖI', 'Khả năng phát hiện hai nhóm sinh viên nguy cơ', chart('06_risk_recall', '4.1cm') + r'''
\begin{alertblock}{Điểm cần ưu tiên cải thiện}
Recall Fail của RF thấp hơn LR ở \textbf{10/10 trường hợp}. Recall Withdrawn ở tuần 24 bằng \textbf{0\% cho cả bốn tổ hợp}.
\end{alertblock}
{\scriptsize Trục tung hai biểu đồ khác nhau để thấy mức Recall Withdrawn rất thấp.}
''', 'Fail là nhóm không đạt và Withdrawn là nhóm rút học, cả hai liên quan đến mục tiêu hỗ trợ sớm. RF cải thiện Macro-F1 nhưng Recall Fail lại giảm. Ở tuần 8 bộ 20, Recall Fail giảm từ khoảng 48,0 xuống 44,3 phần trăm. Recall Withdrawn rất thấp ở mọi phương án và bằng không ở tuần 24 dù vẫn còn mẫu rút học.')

frame(None, 'Recall của cả bốn lớp tại tuần học 8 và 24', chart('07_recall_heatmap', '3.95cm') + r'''
\begin{block}{Mất cân đối giữa các lớp}
Pass được nhận diện tốt hơn nhiều so với Withdrawn và Distinction. Mức tăng chỉ số tổng hợp chưa giải quyết được nhu cầu cảnh báo rút học.
\end{block}
''', 'Cả hai heatmap dùng cùng thang màu từ không đến một. Mỗi hàng là một tổ hợp mô hình và bộ dữ liệu, mỗi cột là một lớp. Mốc 8 thể hiện cảnh báo tương đối sớm; mốc 24 cho thấy vấn đề vẫn tồn tại về sau. Các giá trị là Recall trung bình fold, không phải tỷ lệ gộp trong ma trận OOF.')

frame(None, 'Ma trận nhầm lẫn tại tuần 8: cả bốn tổ hợp', chart('08_confusion_week8', '5.65cm'), 'Mỗi ô có tỷ lệ theo hàng và số lượt học. Hai ô trên là LR và hai ô dưới là RF; trái là 23 biến và phải là 20 biến. Hàng là nhãn thực tế, cột là dự đoán. Các ô ngoài đường chéo, đặc biệt hàng Withdrawn và Fail ở cột Pass, biểu thị sinh viên nguy cơ bị dự đoán là đạt. Tất cả ma trận cùng thang màu và cùng thứ tự nhãn.', 'Dự đoán OOF gộp 5 fold; mỗi ô: tỷ lệ theo hàng và số lượt học. Cùng thang màu 0–1.')

error_table = r'\begin{center}\renewcommand{\arraystretch}{1.22}\begin{tabular}{lccc}\toprule\textbf{Tổ hợp} & \textbf{Withdrawn đúng / 3.275} & \textbf{Fail đúng / 5.599} & \textbf{Fail nhầm Pass}\\\midrule' + '\n'
for model in models:
    for fs in [23, 20]:
        g = cm[(cm.model == model) & (cm.feature_set == fs) & (cm.week == 8)].set_index('y_true')
        counts = [int(g.loc['Withdrawn', 'Withdrawn']), int(g.loc['Fail', 'Fail']), int(g.loc['Fail', 'Pass'])]
        error_table += f'{short[model]}--{fs} & ' + ' & '.join(f'{n:,}'.replace(',', '.') for n in counts) + r'\\'
error_table += r'\bottomrule\end{tabular}\end{center}'
(OUT / 'tables/oof_errors.tex').write_text(error_table, encoding='utf-8')
frame(None, 'Quy mô bỏ sót các lượt học thuộc nhóm nguy cơ', r'\input{tables/oof_errors}' + r'''
\begin{itemize}\setlength{\itemsep}{6pt}
\item \textbf{Withdrawn:} chỉ một phần nhỏ trong 3.275 lượt được phân loại đúng.
\item \textbf{Fail:} còn nhiều lượt bị dự đoán thành Pass, ảnh hưởng việc xác định đối tượng cần hỗ trợ.
\item Cần đánh giá đồng thời \textbf{Recall} và \textbf{Precision} trước khi chọn quy tắc cảnh báo.
\end{itemize}
{\footnotesize Đơn vị đếm: lượt học, không phải số sinh viên duy nhất. Đây là số đếm OOF gộp tại tuần 8.}
''', 'Bảng chuyển các tỷ lệ thành số lượt học cụ thể, giúp thấy quy mô bỏ sót. Một sinh viên có thể có nhiều lượt học, nên em không gọi các số này là số sinh viên duy nhất. Việc tối ưu cảnh báo cần cân bằng bao phủ người nguy cơ với số cảnh báo sai; các thí nghiệm trọng số lớp sẽ làm rõ đánh đổi này.', 'Ma trận nhầm lẫn OOF tại tuần 8, cùng 21.210 lượt học cho mỗi tổ hợp.')

frame(None, 'Vì sao phải thận trọng khi so sánh giữa các mốc?', chart('09_population', '4.05cm') + r'''
\begin{block}{Thành phần mẫu thay đổi}
Số lượt học giảm từ \textbf{22.042 xuống 18.856}; Withdrawn giảm từ \textbf{4.110 xuống 915}. Xu hướng tăng điểm chưa tách được tác động thời gian và thay đổi mẫu.
\end{block}
''', 'Khi dự đoán tại mốc muộn hơn, chỉ giữ các lượt học đủ điều kiện tại mốc đó, nên tập đánh giá thay đổi. Tỷ trọng Withdrawn giảm từ khoảng 18,6 xuống 4,9 phần trăm. Vì vậy không quy toàn bộ tăng Macro-F1 cho việc mô hình nhìn thêm lịch sử học. Để so sánh thuần túy tác động thời gian cần thiết kế cùng nhóm quan sát hoặc phân tích riêng thành phần mẫu.', 'Bảng kiểm tra Train và phân bố lớp theo từng mốc tuần 6.')

frame('PHẦN 04: KẾT LUẬN VÀ ĐỊNH HƯỚNG', 'Kết luận so sánh hai mô hình và hai bộ dữ liệu', r'''
\begin{center}\renewcommand{\arraystretch}{1.45}
\begin{tabular}{p{.25\textwidth}p{.62\textwidth}}\toprule
\textbf{Câu hỏi} & \textbf{Kết quả quan sát được}\\\midrule
RF hay LR? & RF cao hơn Macro-F1 ở 10/10 trường hợp; LR cao hơn Recall Fail ở 10/10 trường hợp.\\
Bộ 23 hay 20? & Với LR: bộ 23 cao hơn ở 5 mốc. Với RF: bộ 20 cao hơn ở 4 mốc.\\
Phương án nghiên cứu tiếp & RF--20 để khảo sát chỉ số tổng hợp; giữ LR--23 làm đối chứng và theo dõi Recall nguy cơ.\\
Đã đáp ứng cảnh báo chưa? & Chưa đủ: Recall Withdrawn còn rất thấp, bằng 0\% ở tuần 24.\\\bottomrule
\end{tabular}\end{center}
\begin{alertblock}{Chưa chốt mô hình cuối cùng}
Lựa chọn phải gắn với yêu cầu phát hiện Fail/Withdrawn và mức cảnh báo sai có thể chấp nhận.
\end{alertblock}
''', 'Em đề xuất tiếp tục với RF bộ 20 vì có lợi thế Macro-F1 ở phần lớn mốc, nhưng vẫn giữ LR bộ 23 để đối chứng. Đây là hướng nghiên cứu, không phải mô hình đã sẵn sàng dùng cho cảnh báo. Nếu mục tiêu chính là không bỏ sót Fail, dữ liệu hiện tại chưa ủng hộ thay LR bằng RF chỉ vì Macro-F1 cao hơn.')

frame(None, 'Giới hạn của kết quả hiện tại', r'''
\begin{enumerate}\setlength{\itemsep}{10pt}
\item \textbf{Phạm vi đánh giá:} mới kiểm định trên Train; Test độc lập chưa được sử dụng.
\item \textbf{Lựa chọn đặc trưng:} bộ 20 từng dùng nhãn toàn Train; cần đưa bước chọn biến vào trong phần fit.
\item \textbf{Thiết lập cơ sở:} chưa tối ưu tham số, trọng số lớp hay sinh mẫu trong các kết quả báo cáo.
\item \textbf{Độ bất định:} fold huấn luyện có chồng lấp; ĐLC không phải khoảng tin cậy, chưa kiểm định ý nghĩa thống kê.
\item \textbf{So sánh theo thời gian:} thành phần lượt học thay đổi giữa các mốc dự đoán.
\end{enumerate}
''', 'Những giới hạn này giúp xác định chính xác điều em đã làm và phần cần làm tiếp. Tiền xử lý trong fold đã kiểm soát việc học tham số từ validation, nhưng không xóa được thiên lệch chọn danh sách 20 đặc trưng trước đó. Chưa có cơ sở nói khác biệt có ý nghĩa thống kê hoặc bộ 20 tương đương bộ 23.')

frame(None, 'Kế hoạch tuần 7: ưu tiên cải thiện cảnh báo sớm', r'''
\begin{center}\renewcommand{\arraystretch}{1.45}
\begin{tabular}{cp{.34\textwidth}p{.49\textwidth}}\toprule
\textbf{Ưu tiên} & \textbf{Công việc dự kiến} & \textbf{Tiêu chí theo dõi}\\\midrule
1 & Khảo sát trọng số lớp trên cùng fold & Precision, Recall, F1 của Fail/Withdrawn và số cảnh báo sai.\\
2 & Khảo sát độ sâu, số mẫu tối thiểu ở lá của RF & Đánh đổi Macro-F1 với khả năng phát hiện nhóm nguy cơ.\\
3 & Kiểm chứng bộ đặc trưng & Chọn biến trong phần fit; so sánh lại bộ 20/23 và LR/RF.\\
4 & Chốt quy trình đánh giá cuối & Xác định tiêu chí lựa chọn trước khi mở Test độc lập.\\\bottomrule
\end{tabular}\end{center}
\begin{block}{Kết quả cần đạt}
Chọn hướng cải thiện có căn cứ cho cảnh báo sớm; tiếp tục bảo toàn Test đến đánh giá cuối.
\end{block}
''', 'Đây là kế hoạch, không phải các thí nghiệm đã thực hiện. Em ưu tiên trọng số lớp trước vì vấn đề nổi bật là bỏ sót nguy cơ; sau đó khảo sát một phạm vi tham số RF có kiểm soát. Việc chọn biến cần được kiểm chứng độc lập hơn trước khi khóa pipeline và đánh giá Test.')

from revise_speaker_notes import load_script, note_text, write_guide
speaker_script = load_script([frame_data[1] for frame_data in frames])
frames = [(section, title, body, note_text(entry), source)
          for (section, title, body, _, source), entry in zip(frames, speaker_script)]

parts = [preamble, r'''
% Stack header and footer components vertically to avoid overflow in the source template.
\renewcommand{\useReportPresentationStyle}{%
  \setbeamercolor{frametitle}{fg=white,bg=HustBlue}%
  \setbeamertemplate{frametitle}{%
    \nointerlineskip
    \makebox[\textwidth][l]{\hspace*{.63cm}\makebox[\textwidth][c]{\vbox{\offinterlineskip%
      \begin{beamercolorbox}[wd=\paperwidth,ht=.90cm,dp=.14cm,leftskip=.64cm]{frametitle}%
        {\color{HustGold}\tiny\bfseries\insertsectionhead}\par
        {\color{white}\large\bfseries\insertframetitle}\par
      \end{beamercolorbox}%
      \hbox{\color{HustRed}\rule{\paperwidth}{1.5pt}}%
    }}}\par
  }%
  \setbeamertemplate{footline}{%
    \vbox{\offinterlineskip%
      \hbox{\color{HustRed}\rule{\paperwidth}{.65pt}}%
      \begin{beamercolorbox}[wd=\paperwidth,ht=.23cm,dp=.15cm,leftskip=.65cm,rightskip=.60cm]{normal text}%
        {\color{HustBlue}\tiny\bfseries ĐẠI HỌC BÁCH KHOA HÀ NỘI}%
        \hfill {\color{HustBlue}\tiny Project I -- OULAD \quad Tuần 5--6}%
        \hfill {\color{HustBlue}\scriptsize\insertframenumber/\inserttotalframenumber}%
      \end{beamercolorbox}%
    }%
  }%
}
\setbeamercolor{block title}{fg=HustBlue,bg=HustBlue!10}
\setbeamercolor{block body}{fg=black,bg=gray!4}
\setbeamercolor{block title alerted}{fg=HustRed,bg=HustRed!10}
\setbeamercolor{block body alerted}{fg=black,bg=HustRed!3}
\setbeamerfont{block title}{size=\normalsize,series=\bfseries}
\setbeamertemplate{navigation symbols}{}
\begin{document}
\HustWhiteTitlePage
\resetPageCount\showPageNumber\useStyleHustFull\useThinBar\useReportPresentationStyle
''']
for section, title, body, note, source in frames:
    for stretch in ['1.6', '1.55', '1.45', '1.4', '1.35']:
        body = body.replace(r'\arraystretch}{' + stretch + '}', r'\arraystretch}{1.22}')
    if section:
        parts.append(r'\section{' + section + '}\n')
    size = r'\footnotesize' if title == 'Cấu hình hai mô hình trong thực nghiệm' else r'\small'
    parts.append(r'\begin{frame}[t]{' + title + '}\n' + size + '\n' + body + '\n' + r'\src{' + source + '}\n' + r'\note{' + note + '}\n' + r'\end{frame}' + '\n')
parts.append(r'\end{document}')
(OUT / 'main.tex').write_text('\n'.join(parts), encoding='utf-8')

# Spoken wording and presenter cues share one source with the Beamer notes.
write_guide(OUT, speaker_script)

for fs in [23, 20]:
    t = r'\begin{center}\renewcommand{\arraystretch}{1.45}\begin{tabular}{clccc}\toprule\textbf{Tuần} & \textbf{Mô hình} & \textbf{Macro-F1} & \textbf{Balanced Acc.} & \textbf{Accuracy}\\\midrule'
    for week in weeks:
        for model in models:
            t += f'{week} & {short[model]} & ' + ' & '.join(number(value(model, fs, week, m + '_mean')) + r' $\pm$ ' + number(value(model, fs, week, m + '_std')) for m in ['f1_macro', 'balanced_accuracy', 'accuracy']) + r'\\'
    t += r'\bottomrule\end{tabular}\end{center}'
    (OUT / f'tables/detail_{fs}.tex').write_text(t, encoding='utf-8')

(OUT / 'README.md').write_text('''# Slide báo cáo tiến độ tuần 5–6

Mẫu: slide Beamer 16:9 trong ZIP tuần 3–4 do người dùng cung cấp; giữ bìa trắng,
màu xanh–đỏ HUST, thông tin sinh viên và giảng viên. Nội dung được tổng hợp từ
báo cáo tuần 5 và 6 cùng bảng thực nghiệm trong dự án. Hai bộ dữ liệu là hai
biến thể đặc trưng 23/20 của cùng OULAD.

## Mở và chỉnh sửa

- `main.tex`: slide chính, 19 trang nội dung và 1 bìa; ghi chú trong `\\note`.
- `speaker_notes.tex`: kịch bản báo cáo liền mạch; mỗi phần nêu kết quả, nhận xét và có câu dẫn sang slide tiếp theo.
- `speaker_script.json`: lời nói tiếp nối các tuần trước và gợi ý chỉ hình; đồng bộ vào PDF ghi chú và ghi chú Beamer bằng `report/revise_speaker_notes.py` trong dự án.
- `figures/`: 9 biểu đồ, cả PDF vector và PNG; bìa lấy từ mẫu được cung cấp.
- `data/`: số liệu tổng hợp dùng để kiểm chứng; không chứa dữ liệu cá nhân OOF.
- `tables/`: bảng được sinh trực tiếp từ kết quả, không nhập số bằng tay.

Upload ZIP lên Overleaf, chọn `main.tex`, compiler **pdfLaTeX**, biên dịch hai lần.
Đổi main document thành `speaker_notes.tex` để biên dịch ghi chú thuyết trình.
Không cần Python để biên dịch hai PDF. Theme HUST rời là tùy chọn; bộ nguồn tự
chạy với giao diện dự phòng giống mẫu. `template_original_main.tex` chỉ giữ lại
mẫu gốc để đối chiếu, không chọn làm main document.

## Số liệu và phạm vi

Toàn bộ là CV 5 fold trên Train; chưa đánh giá Test. TB ± ĐLC mẫu giữa fold.
Chênh lệch ghép cặp được tính trong từng fold rồi mới tổng hợp. Ma trận dùng OOF
gộp, chuẩn hóa theo hàng; tỷ lệ có thể khác Recall trung bình fold.
Bộ 20 đã được chọn từ nhãn toàn Train; chưa độc lập với bước chọn đặc trưng.
Các kế hoạch trọng số lớp, tối ưu RF và đánh giá Test chưa phải kết quả đã có.

Tạo lại nội dung và hình: chạy `report/build_week5_6_slides.py` bằng Python có
pandas, numpy, matplotlib. Script dùng ZIP mẫu tại Downloads và bảng có sẵn;
không huấn luyện mô hình, không đọc Test. `source_manifest.json` lưu hash nguồn.
''', encoding='utf-8')

manifest = {'template_zip': template.name, 'template_sha256': hashlib.sha256(template.read_bytes()).hexdigest(),
    'sources_sha256': inputs, 'summary_statistic_checks': checks, 'paired_model_checks': 10,
    'paired_feature_checks': 10, 'confusion_population_checks': 20,
    'content_slides': len(frames), 'figures': 9, 'models_retrained': 0, 'test_files_opened': [],
    'scope': '5-fold student-grouped CV on Train only; fixed feature lists; not independent of prior feature selection',
    'generated_on': '2026-11-23'}
(OUT / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'directory': str(OUT), 'slides_including_cover': len(frames) + 1, 'figures': 9, 'statistic_checks': checks}, ensure_ascii=False))
