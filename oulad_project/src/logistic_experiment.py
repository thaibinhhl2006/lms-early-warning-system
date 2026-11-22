"""Thực nghiệm tuần 5: Logistic Regression, chỉ trên Train và fold đã lưu.

Không thay đổi module tuần 4. Notebook điều phối chạy thử tuần 8 trước khi mở rộng.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import modeling_pipeline as mp

ROOT = mp.ROOT
TABLE_DIR = ROOT / 'report' / 'tables'
FIG_DIR = ROOT / 'report' / 'figures'
FEATURE_SETS = {'23': list(mp.ALL_FEATURES), '20': mp.load_selected_features()}
DROPPED = {'avg_clicks_per_day', 'imd_band_missing', 'gender'}
MODEL_PARAMS = dict(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None,
                    random_state=mp.SEED)
METRICS = ['f1_macro', 'balanced_accuracy', 'accuracy'] + [
    f'{metric}_{label}' for label in mp.LABELS for metric in ['precision', 'recall', 'f1']
]
COLORS = {'23': '#2563a6', '20': '#d26930',
          'most_frequent': '#777777', 'stratified': '#458475'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_table(frame, name):
    if not name.startswith('5_'):
        raise ValueError('Chỉ được xuất báo cáo có tiền tố 5_')
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f'{name}.csv'
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')
    return path


def save_figure(fig, name):
    if not name.startswith('5_'):
        raise ValueError('Chỉ được xuất báo cáo có tiền tố 5_')
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f'{name}.png'
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    return path


def protected_snapshot():
    """Bảo vệ dữ liệu, notebook và báo cáo cũ bằng hash byte, gồm Test chỉ để kiểm tra byte."""
    paths = [*ROOT.glob('*.ipynb'), ROOT / 'src' / 'modeling_pipeline.py']
    paths += [p for folder in ['data', 'report'] for p in (ROOT / folder).rglob('*')
              if p.is_file() and not p.name.startswith('5_')
              and p.name != 'studentVle.csv']
    paths = [p for p in paths if p.name != 'logistic_regression.ipynb']
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def audit_repository():
    """Đối chiếu hash nguyên trạng/LF/CRLF, schema, số dòng; không sửa manifest."""
    fm = json.loads(mp.FEATURE_MANIFEST_PATH.read_text(encoding='utf-8'))
    sm = json.loads((mp.PRE_DIR / 'split_manifest.json').read_text(encoding='utf-8'))
    mm = json.loads((mp.MODEL_DATA_DIR / 'modeling_manifest.json').read_text(encoding='utf-8'))
    assert len(FEATURE_SETS['23']) == len(set(FEATURE_SETS['23'])) == 23
    assert len(FEATURE_SETS['20']) == len(set(FEATURE_SETS['20'])) == 20
    assert set(FEATURE_SETS['20']) < set(FEATURE_SETS['23'])
    assert set(FEATURE_SETS['23']) - set(FEATURE_SETS['20']) == DROPPED
    assert mm['feature_columns'] == FEATURE_SETS['20']
    assert sm['random_state'] == mp.SEED == 42 and sm['n_folds'] == mp.N_FOLDS == 5
    assert sm['target_labels'] == mm['target_labels'] == mp.LABELS
    references = [(p, h, 'modeling_manifest.sources') for p, h in mm['sources'].items()]
    references += [(sm['assignment_file'], sm['assignment_sha256'], 'split_manifest')]
    references += [(sm['source'], sm['source_sha256'], 'split_manifest.source')]
    references += [(d['Tệp'], d['SHA-256'], 'feature_manifest.datasets') for d in fm['datasets']]
    # Không đọc file weekN_test.csv để đánh giá hay kiểm tra nội dung.
    references += [(d['Tệp'], d['SHA-256'], 'modeling_manifest.files')
                   for d in mm['files'] if d['Phần dữ liệu'] == 'train']
    rows = []
    for rel, expected, origin in references:
        path = ROOT / Path(rel.replace('\\', '/'))
        raw = path.read_bytes()
        lf = raw.replace(b'\r\n', b'\n')
        variants = {'exact': raw, 'LF': lf, 'CRLF': lf.replace(b'\n', b'\r\n')}
        match = next((name for name, data in variants.items()
                      if hashlib.sha256(data).hexdigest() == expected), 'MISMATCH')
        row = dict(path=rel, reference=origin, expected_sha256=expected,
                   actual_sha256=hashlib.sha256(raw).hexdigest(), match=match)
        rows.append(row)
        if match == 'MISMATCH':
            save_table(pd.DataFrame(rows), '5_2_0_manifest_audit')
            raise ValueError(f'Checksum thay đổi ngoài LF/CRLF: {rel}; cần điều tra trước khi chạy.')
    audit = pd.DataFrame(rows)
    save_table(audit, '5_2_0_manifest_audit')
    # Header và số bản ghi tích hợp được kiểm tra mà không phân tích nhãn Test.
    schema_rows = []
    expected_columns = fm['id_columns'] + fm['metadata_columns'] + fm['feature_columns'] + [mp.TARGET]
    for d in fm['datasets']:
        if 'oulad_week' not in d['Tệp']:
            continue
        path = ROOT / d['Tệp']
        import csv
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.reader(handle)
            header = next(reader)
            n_rows = sum(1 for _ in reader)
        assert header == expected_columns, f'Schema không khớp: {path.name}'
        assert n_rows == d['Số dòng'] and len(header) == d['Số cột']
        schema_rows.append(dict(path=d['Tệp'], n_rows=n_rows, n_columns=len(header)))
    schema = pd.DataFrame(schema_rows)
    save_table(schema, '5_2_0_schema_audit')
    assignment = mp.load_split_assignment()
    assert not assignment['id_student'].duplicated().any()
    assert set(assignment['split']) == {'train', 'test'}
    train = assignment[assignment['split'] == 'train']
    assert train['fold'].notna().all() and set(train['fold']) == set(range(1, 6))
    assert assignment.loc[assignment['split'] == 'test', 'fold'].isna().all()
    assert len(assignment) == sm['n_students']['total']
    assert len(train) == sm['n_students']['train']
    assert len(assignment) - len(train) == sm['n_students']['test']
    return audit, schema


def load_verified_train(week):
    """Lọc ID Train trong từng chunk trước khi ghép; không tạo DataFrame Test.

    load_week_split của tuần 4 tạo cả train_df và test_df; hàm nhỏ này chỉ nạp
    phần Train, tái sử dụng assignment và giữ thứ tự dòng gốc như module cũ.
    """
    assignment = mp.load_split_assignment()
    train_assignment = assignment.loc[assignment['split'] == 'train', ['id_student', 'fold']]
    train_ids = set(train_assignment['id_student'])
    path = mp.PRE_DIR / f'oulad_week{week}.csv'
    chunks = [chunk.loc[chunk['id_student'].isin(train_ids)].copy()
              for chunk in pd.read_csv(path, chunksize=10000)]
    frame = pd.concat(chunks, ignore_index=True).merge(
        train_assignment, on='id_student', how='left', validate='many_to_one', sort=False)
    frame['fold'] = frame['fold'].astype(int)
    assert not frame[mp.STUDENT_KEY].duplicated().any()
    assert frame['id_student'].isin(train_ids).all()
    assert frame.groupby('id_student')['fold'].nunique().eq(1).all()
    assert set(frame['prediction_week']) == {week}
    assert set(frame['cutoff_day']) == {week * 7 - 1}
    assert set(frame[mp.TARGET]) == set(mp.LABELS)
    assert frame[mp.TARGET].notna().all()
    splits = mp.cv_splits(frame)
    seen = np.zeros(len(frame), dtype=int)
    for k, (fit, val) in enumerate(splits, 1):
        assert len(fit) and len(val)
        assert not set(frame.iloc[fit]['id_student']) & set(frame.iloc[val]['id_student'])
        assert frame.iloc[val]['fold'].eq(k).all()
        assert set(frame.iloc[fit][mp.TARGET]) == set(frame.iloc[val][mp.TARGET]) == set(mp.LABELS)
        seen[val] += 1
    assert (seen == 1).all()
    x23, y23 = mp.make_xy(frame, FEATURE_SETS['23'])
    x20, y20 = mp.make_xy(frame, FEATURE_SETS['20'])
    pd.testing.assert_series_equal(y23, y20)
    pd.testing.assert_frame_equal(x23[FEATURE_SETS['20']], x20)
    forbidden = set(mp.STUDENT_KEY + ['prediction_week', 'cutoff_day', 'fold', mp.TARGET,
                                      'date_unregistration', 'score', 'split'])
    assert not forbidden & set(x23.columns)
    back = mp.load_modeling_data(week, 'train')
    cols = mp.STUDENT_KEY + ['prediction_week', 'cutoff_day'] + FEATURE_SETS['20'] + [mp.TARGET, 'fold']
    assert len(back) == len(frame) and list(back.columns) == cols
    # Đối chiếu thứ tự khóa trước, sau đó toàn bộ giá trị; chỉ bỏ khác biệt dtype lưu trữ.
    for col in cols:
        if col in mp.CAT_COLS + mp.STUDENT_KEY[:2] + [mp.TARGET]:
            pd.testing.assert_series_equal(frame[col].astype('string'), back[col].astype('string'))
        else:
            np.testing.assert_allclose(frame[col].to_numpy(float), back[col].to_numpy(float),
                                       rtol=1e-12, atol=1e-12, equal_nan=True,
                                       err_msg=f'Tuần {week}: khác cột {col}')
    mm = json.loads((mp.MODEL_DATA_DIR / 'modeling_manifest.json').read_text(encoding='utf-8'))
    ref = next(d for d in mm['files'] if d['Mốc dự đoán (tuần)'] == week and d['Phần dữ liệu'] == 'train')
    assert len(frame) == ref['Số lượt học'] and frame['id_student'].nunique() == ref['Số sinh viên']
    assert back.shape[1] == ref['Số cột']
    return frame


def build_logistic(features):
    """L2 mặc định: tránh truyền penalty/multi_class đã deprecated ở API mới."""
    numeric = [c for c in features if c not in mp.CAT_COLS + ['imd_band_missing']]
    scale = ColumnTransformer([('numeric', StandardScaler(), numeric)],
                              remainder='passthrough', verbose_feature_names_out=False)
    scale.set_output(transform='pandas')
    return Pipeline([
        ('prepare', mp.build_preprocessor(features)),
        ('scale', scale),
        ('clf', LogisticRegression(**MODEL_PARAMS)),
    ])


def evaluate_oof(frame, week, feature_set):
    """Mở rộng evaluate_cv: lưu OOF, xác suất, tên cột và chẩn đoán hội tụ."""
    features = FEATURE_SETS[feature_set]
    X, y = mp.make_xy(frame, features)
    splits = mp.cv_splits(frame)
    model = build_logistic(features)
    rows, predictions, columns, warning_rows = [], [], [], []
    for fold, (fit, val) in enumerate(splits, 1):
        fitted = clone(model)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with threadpool_limits(limits=1):
                fitted.fit(X.iloc[fit], y.iloc[fit])
        elapsed = time.perf_counter() - start
        for item in caught:
            warning_rows.append(dict(week=week, feature_set=feature_set, fold=fold,
                                     category=item.category.__name__, message=str(item.message)))
            warnings.warn(str(item.message), item.category, stacklevel=2)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            save_table(pd.DataFrame(warning_rows), '5_3_1_warnings')
            raise RuntimeError('Logistic Regression chưa hội tụ; dừng trước khi mở rộng thí nghiệm.')
        transform = fitted[:-1]
        for idx in (fit, val):
            transformed = transform.transform(X.iloc[idx])
            assert np.isfinite(transformed.to_numpy(dtype=float)).all(), 'NaN/inf sau tiền xử lý'
        names = list(transform.get_feature_names_out())
        assert names == list(transformed.columns) and len(names) == len(set(names))
        assert not set(mp.STUDENT_KEY + ['fold', mp.TARGET, 'date_unregistration', 'score']) & set(names)
        for position, name in enumerate(names):
            columns.append(dict(week=week, feature_set=feature_set, fold=fold,
                                position=position, name=name))
        with threadpool_limits(limits=1):
            pred = fitted.predict(X.iloc[val]).astype(str)
            proba = fitted.predict_proba(X.iloc[val])
        assert np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)
        truth = y.iloc[val].astype(str).to_numpy()
        p, r, f, support = precision_recall_fscore_support(truth, pred, labels=mp.LABELS, zero_division=0)
        row = dict(week=week, feature_set=feature_set, fold=fold, n_fit=len(fit), n_val=len(val),
                   n_features_raw=len(features), n_features_transformed=len(names),
                   n_iter=int(fitted['clf'].n_iter_.max()), fit_seconds=elapsed,
                   n_warnings=len(caught), accuracy=accuracy_score(truth, pred),
                   balanced_accuracy=balanced_accuracy_score(truth, pred),
                   f1_macro=f1_score(truth, pred, labels=mp.LABELS, average='macro', zero_division=0))
        for i, label in enumerate(mp.LABELS):
            row.update({f'precision_{label}': p[i], f'recall_{label}': r[i],
                        f'f1_{label}': f[i], f'support_{label}': int(support[i])})
        assert all(0 <= row[m] <= 1 for m in METRICS)
        assert row['n_iter'] < MODEL_PARAMS['max_iter']
        rows.append(row)
        oof = frame.iloc[val][mp.STUDENT_KEY].copy()
        oof.insert(0, 'row_index', val)
        oof.insert(0, 'fold', fold)
        oof.insert(0, 'feature_set', feature_set)
        oof.insert(0, 'week', week)
        oof['y_true'], oof['y_pred'] = truth, pred
        class_order = list(fitted['clf'].classes_)
        for label in mp.LABELS:
            oof[f'probability_{label}'] = proba[:, class_order.index(label)]
        predictions.append(oof)
        print(f'Tuần {week}, {feature_set} đặc trưng, fold {fold}: '
              f'Macro-F1={row["f1_macro"]:.4f}; {row["n_iter"]} vòng lặp', flush=True)
    oof = pd.concat(predictions, ignore_index=True).sort_values('row_index').reset_index(drop=True)
    np.testing.assert_array_equal(oof['row_index'], np.arange(len(frame)))
    assert not oof[mp.STUDENT_KEY].duplicated().any()
    pd.testing.assert_frame_equal(oof[mp.STUDENT_KEY], frame[mp.STUDENT_KEY], check_dtype=False)
    return {'folds': pd.DataFrame(rows), 'oof': oof, 'columns': pd.DataFrame(columns),
            'warnings': pd.DataFrame(warning_rows, columns=['week', 'feature_set', 'fold', 'category', 'message'])}


def collect_runs(runs):
    return {key: pd.concat([r[key] for r in runs.values()], ignore_index=True)
            for key in ['folds', 'oof', 'columns', 'warnings']}


def summarize(folds, group=('week', 'feature_set')):
    result = folds.groupby(list(group), sort=True)[METRICS].agg(['mean', 'std']).reset_index()
    result.columns = ['_'.join(filter(None, c)) if isinstance(c, tuple) else c for c in result.columns]
    return result


def evaluate_dummies(frames):
    """Chạy lại hai đối chứng cùng quan sát/fold; tái sử dụng evaluate_cv tuần 4."""
    rows, cms = [], []
    for week, frame in frames.items():
        X, y = mp.make_xy(frame, FEATURE_SETS['20'])
        for strategy in ['most_frequent', 'stratified']:
            model = DummyClassifier(strategy=strategy, random_state=mp.SEED)
            folds, cm = mp.evaluate_cv(model, X, y, mp.cv_splits(frame))
            folds.insert(0, 'strategy', strategy)
            folds.insert(0, 'week', week)
            rows.append(folds)
            for i, label in enumerate(mp.LABELS):
                cms.append(dict(week=week, strategy=strategy, y_true=label,
                                **{lab: int(cm[i, j]) for j, lab in enumerate(mp.LABELS)}))
    folds = pd.concat(rows, ignore_index=True)
    path = TABLE_DIR / '4_6_2_baseline_folds.csv'
    audit_rows = []
    if path.exists():
        old = pd.read_csv(path).rename(columns={'Mốc dự đoán (tuần)': 'week',
                                               'Chiến lược': 'strategy', 'Vòng CV': 'fold'})
        keys = ['week', 'strategy', 'fold']
        compare = ['n_fit', 'n_val'] + METRICS
        merged = folds.merge(old, on=keys, suffixes=('_new', '_old'), how='outer',
                             validate='one_to_one', indicator=True)
        for _, row in merged.iterrows():
            both = row['_merge'] == 'both'
            delta = max(abs(row[f'{c}_new'] - row[f'{c}_old']) for c in compare) if both else np.nan
            audit_rows.append({**{k: row[k] for k in keys}, 'same_fold_sizes_and_metrics':
                               bool(both and delta < 1e-12), 'max_abs_difference': delta})
    else:
        audit_rows.append(dict(same_fold_sizes_and_metrics=False, reason='Không có bảng tuần 4'))
    audit = pd.DataFrame(audit_rows)
    save_table(folds, '5_4_2_dummy_folds')
    save_table(summarize(folds, ('week', 'strategy')), '5_4_2_dummy_summary')
    save_table(pd.DataFrame(cms), '5_4_2_dummy_confusion')
    save_table(audit, '5_4_2_old_baseline_audit')
    return folds, audit


def export_results(collected, dummy_folds):
    folds, oof = collected['folds'], collected['oof']
    assert len(folds) == 50 and not folds[['week', 'feature_set', 'fold']].duplicated().any()
    summary = summarize(folds)
    cm_rows, pooled_rows = [], []
    for (week, fs), group in oof.groupby(['week', 'feature_set']):
        cm = confusion_matrix(group['y_true'], group['y_pred'], labels=mp.LABELS)
        assert cm.sum() == len(group)
        for i, label in enumerate(mp.LABELS):
            cm_rows.append(dict(week=week, feature_set=fs, y_true=label,
                                **{lab: int(cm[i, j]) for j, lab in enumerate(mp.LABELS)}))
        pooled_rows.append(dict(week=week, feature_set=fs, n_oof=len(group),
                               pooled_oof_f1_macro=f1_score(group['y_true'], group['y_pred'],
                                                           labels=mp.LABELS, average='macro', zero_division=0)))
    paired = folds[folds['feature_set'] == '20'].merge(
        folds[folds['feature_set'] == '23'], on=['week', 'fold'], suffixes=('_20', '_23'), validate='one_to_one')
    delta = paired[['week', 'fold']].copy()
    for metric in METRICS:
        delta[f'delta_{metric}'] = paired[f'{metric}_20'] - paired[f'{metric}_23']
    dsummary = delta.groupby('week').agg(
        delta_f1_macro_mean=('delta_f1_macro', 'mean'), delta_f1_macro_std=('delta_f1_macro', 'std'),
        delta_f1_macro_min=('delta_f1_macro', 'min'), delta_f1_macro_max=('delta_f1_macro', 'max'),
        positive_folds=('delta_f1_macro', lambda s: int((s > 0).sum())),
        negative_folds=('delta_f1_macro', lambda s: int((s < 0).sum())),
        delta_recall_Fail_mean=('delta_recall_Fail', 'mean'),
        delta_recall_Fail_std=('delta_recall_Fail', 'std'),
        delta_recall_Withdrawn_mean=('delta_recall_Withdrawn', 'mean'),
        delta_recall_Withdrawn_std=('delta_recall_Withdrawn', 'std'),
    ).reset_index()
    for name, table in [
        ('5_3_3_logistic_cv_folds', folds), ('5_3_3_oof_predictions', oof),
        ('5_3_3_transformed_columns', collected['columns']), ('5_3_1_warnings', collected['warnings']),
        ('5_4_1_logistic_metrics_summary', summary), ('5_4_1_pooled_oof_metrics', pd.DataFrame(pooled_rows)),
        ('5_4_3_confusion_counts', pd.DataFrame(cm_rows)),
        ('5_5_2_paired_fold_delta', delta), ('5_5_2_feature_set_delta', dsummary),
    ]:
        save_table(table, name)
    ds = summarize(dummy_folds, ('week', 'strategy'))
    comparison = pd.concat([
        summary[['week', 'feature_set', 'f1_macro_mean', 'f1_macro_std']].rename(columns={'feature_set': 'model'}),
        ds[['week', 'strategy', 'f1_macro_mean', 'f1_macro_std']].rename(columns={'strategy': 'model'}),
    ], ignore_index=True)
    save_table(comparison, '5_4_2_model_comparison')
    return summary, dsummary, comparison


def plot_macro(summary):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for fs in ['23', '20']:
        s = summary[summary['feature_set'] == fs].sort_values('week')
        ax.errorbar(s['week'], s['f1_macro_mean'], yerr=s['f1_macro_std'], marker='o',
                    capsize=4, color=COLORS[fs], label=f'{fs} đặc trưng', linewidth=2)
    ax.set(xticks=mp.WEEKS, xlabel='Mốc dự đoán (tuần)', ylabel='Macro-F1 trung bình ± ĐLC 5 fold',
           title='Logistic Regression theo mốc dự đoán')
    ax.legend(); fig.tight_layout()
    save_figure(fig, '5_4_4_macro_f1_by_week')
    return fig


def plot_recall(summary, week=8):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(mp.LABELS))
    for offset, fs in [(-0.18, '23'), (0.18, '20')]:
        row = summary[(summary['week'] == week) & (summary['feature_set'] == fs)].iloc[0]
        ax.bar(positions + offset, [row[f'recall_{lab}_mean'] for lab in mp.LABELS], width=0.36,
               yerr=[row[f'recall_{lab}_std'] for lab in mp.LABELS], capsize=3,
               color=COLORS[fs], label=f'{fs} đặc trưng')
    ax.set(xticks=positions, xticklabels=mp.LABELS, ylim=(0, 1), xlabel='Lớp kết quả',
           ylabel='Recall trung bình ± ĐLC 5 fold', title=f'Recall theo lớp tại tuần {week}')
    ax.legend(); fig.tight_layout()
    save_figure(fig, '5_4_3_recall_by_class')
    return fig


def plot_confusion(oof, week=8):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    keys = mp.STUDENT_KEY + ['row_index', 'fold', 'y_true']
    a = oof[(oof['week'] == week) & (oof['feature_set'] == '23')].sort_values('row_index')
    b = oof[(oof['week'] == week) & (oof['feature_set'] == '20')].sort_values('row_index')
    pd.testing.assert_frame_equal(a[keys].reset_index(drop=True), b[keys].reset_index(drop=True))
    for ax, fs, group in zip(axes, ['23', '20'], [a, b]):
        cm = confusion_matrix(group['y_true'], group['y_pred'], labels=mp.LABELS)
        norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
        for i in range(len(mp.LABELS)):
            for j in range(len(mp.LABELS)):
                ax.text(j, i, f'{norm[i, j]:.1%}', ha='center', va='center',
                        color='white' if norm[i, j] > 0.5 else 'black', fontsize=10)
        ax.set(xticks=range(4), yticks=range(4), xticklabels=mp.LABELS, yticklabels=mp.LABELS,
               xlabel='Nhãn dự đoán', ylabel='Nhãn thật', title=f'{fs} đặc trưng — tuần {week}')
        ax.grid(False)
    fig.colorbar(im, ax=axes, label='Tỷ lệ theo nhãn thật', shrink=0.8)
    save_figure(fig, '5_4_3_confusion_matrices')
    return fig


def plot_dummy(comparison):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = {'23': 'Logistic Regression — 23 đặc trưng', '20': 'Logistic Regression — 20 đặc trưng',
              'most_frequent': 'Dummy — luôn đoán lớp đông nhất',
              'stratified': 'Dummy — ngẫu nhiên theo tỷ lệ lớp'}
    for model in ['most_frequent', 'stratified', '23', '20']:
        s = comparison[comparison['model'] == model].sort_values('week')
        ax.errorbar(s['week'], s['f1_macro_mean'], yerr=s['f1_macro_std'], capsize=3,
                    marker='o', color=COLORS[model], label=labels[model],
                    linestyle='--' if model in ['most_frequent', 'stratified'] else '-')
    ax.set(xticks=mp.WEEKS, xlabel='Mốc dự đoán (tuần)', ylabel='Macro-F1 trung bình ± ĐLC 5 fold',
           title='So sánh với hai mô hình đối chứng trên cùng phần Train và fold')
    ax.legend(fontsize=8, loc='best'); fig.tight_layout()
    save_figure(fig, '5_4_2_dummy_comparison')
    return fig


def removed_feature_audit(frames):
    rows = []
    for week, frame in sorted(frames.items()):
        difference = frame['avg_clicks_per_day'] - frame['total_clicks'] / (frame['cutoff_day'] + 1)
        rows.append(dict(week=week, max_avg_clicks_identity_error=float(difference.abs().max()),
                         imd_flag_equals_unknown=bool(np.array_equal(
                             frame['imd_band_missing'].to_numpy(), frame['imd_band'].eq('Unknown').astype(int))),
                         n_gender_values=int(frame['gender'].nunique())))
    result = pd.DataFrame(rows)
    assert result['max_avg_clicks_identity_error'].lt(1e-10).all()
    assert result['imd_flag_equals_unknown'].all()
    save_table(result, '5_5_3_removed_feature_audit')
    return result


def conclusion(summary, delta, comparison):
    """Nhận xét chỉ được tạo từ kết quả thực nghiệm hiện tại."""
    lines = []
    for fs in ['23', '20']:
        s = summary[summary['feature_set'] == fs].sort_values('week')
        lines.append(f'- Bộ {fs}: Macro-F1 trung bình từ {s["f1_macro_mean"].min():.4f} đến '
                     f'{s["f1_macro_mean"].max():.4f}; tuần 4 = {s.iloc[0]["f1_macro_mean"]:.4f}, '
                     f'tuần 24 = {s.iloc[-1]["f1_macro_mean"]:.4f}.')
    gaps = []
    for week in mp.WEEKS:
        rows = comparison[comparison['week'] == week].set_index('model')
        for fs in ['23', '20']:
            for strat in ['most_frequent', 'stratified']:
                gaps.append(rows.loc[fs, 'f1_macro_mean'] - rows.loc[strat, 'f1_macro_mean'])
    lines.append(f'**Câu hỏi 1.** Chênh lệch nhỏ nhất giữa Logistic Regression và từng đối chứng '
                 f'trên mọi mốc/bộ là {min(gaps):+.4f} Macro-F1; '
                 + ('cả hai bộ đều vượt cả hai DummyClassifier tại cả năm mốc.' if min(gaps) > 0
                    else 'cần xem riêng các mốc chưa vượt đối chứng trong bảng so sánh.'))
    lines.append('**Câu hỏi 2.** Chênh lệch ghép cặp Δ = Macro-F1(20) − Macro-F1(23):')
    for _, row in delta.iterrows():
        lines.append(f'- Tuần {int(row.week)}: Δ trung bình {row.delta_f1_macro_mean:+.4f}, '
                     f'ĐLC {row.delta_f1_macro_std:.4f}; khoảng giữa fold '
                     f'[{row.delta_f1_macro_min:+.4f}; {row.delta_f1_macro_max:+.4f}], '
                     f'{int(row.positive_folds)}/5 fold dương, {int(row.negative_folds)}/5 fold âm; '
                     f'Δ Recall Fail {row.delta_recall_Fail_mean:+.4f}, '
                     f'Withdrawn {row.delta_recall_Withdrawn_mean:+.4f}.')
    largest = delta.loc[delta['delta_f1_macro_mean'].abs().idxmax()]
    lines.append(f'Mốc có |Δ trung bình| lớn nhất là tuần {int(largest.week)} '
                 f'({largest.delta_f1_macro_mean:+.4f}). Đây là mô tả số liệu, chưa phải kết luận ý nghĩa thống kê.')
    n_lower = int((delta['delta_f1_macro_mean'] < 0).sum())
    n_all_lower = int((delta['negative_folds'] == mp.N_FOLDS).sum())
    lines.append(f'Bộ 20 có Macro-F1 trung bình thấp hơn tại {n_lower}/5 mốc; '
                 f'{n_all_lower}/5 mốc có cả năm chênh lệch fold âm. '
                 f'Giảm ba đầu vào tương ứng {100 * 3 / 23:.2f}% số đặc trưng gốc. '
                 'Kết quả cho phép cân nhắc bộ 20 như phương án đơn giản hơn, kèm chênh lệch hiệu năng '
                 'đã định lượng ở trên; mức suy giảm có chấp nhận được hay không còn phụ thuộc yêu cầu ứng dụng. '
                 'Chưa có ngưỡng tương đương được xác định trước hoặc kiểm định tương đương; '
                 'không khẳng định bộ 20 tốt hơn hay tương đương thống kê.')
    s8 = summary[summary['week'] == 8].set_index('feature_set')
    for fs in ['23', '20']:
        lines.append(f'Tuần 8, bộ {fs}: Recall Fail {s8.loc[fs,"recall_Fail_mean"]:.4f} '
                     f'± {s8.loc[fs,"recall_Fail_std"]:.4f}; Withdrawn '
                     f'{s8.loc[fs,"recall_Withdrawn_mean"]:.4f} ± {s8.loc[fs,"recall_Withdrawn_std"]:.4f}.')
    lines.append('Vượt đối chứng trên Macro-F1 chưa đủ để kết luận phát hiện tốt sinh viên nguy cơ. '
                 'Recall Withdrawn và Distinction ở tuần 8 đều thấp trong bảng kết quả; '
                 'mô hình còn bỏ sót phần lớn hai lớp này. Cần cải thiện khả năng phát hiện trước khi '
                 'cân nhắc ứng dụng cảnh báo sớm; thực nghiệm hiện tại chỉ là mô hình cơ sở.')
    lines.append('**Giới hạn.** Bộ 20 đã được chọn với thông tin nhãn trên Train tuần 4, gồm cả các '
                 'validation fold hiện tại. CV này là kiểm chứng bước đầu của hai danh sách cố định, '
                 'không độc lập hoàn toàn với lựa chọn đặc trưng. Các fold có phần fit chồng lấp; '
                 'ĐLC không phải sai số chuẩn hay khoảng tin cậy. Từng tuần có quần thể còn đủ điều kiện '
                 'khác nhau, nên xu hướng theo tuần không chỉ phản ánh thời gian quan sát dài hơn. '
                 'Không có kiểm định ý nghĩa thống kê, đánh giá công bằng theo nhóm hoặc đánh giá Test.')
    lines.append('**Hướng tiếp theo.** So sánh Random Forest ở tuần sau theo cùng phương án chia; '
                 'nghiên cứu quy trình chọn đặc trưng nằm hoàn toàn trong fold và đánh giá theo nhóm. '
                 'Test tiếp tục được giữ cho lần đánh giá cuối cùng sau khi chốt quy trình.')
    return '\n\n'.join(lines)


def finalize(frames, collected, summary, delta, comparison, protected_before, baseline_audit):
    after = {rel: sha256(ROOT / rel) for rel in protected_before}
    integrity = pd.DataFrame([dict(path=rel, sha256_before=value, sha256_after=after[rel],
                                   unchanged=value == after[rel]) for rel, value in protected_before.items()])
    save_table(integrity, '5_6_integrity')
    assert integrity['unchanged'].all(), 'Đã thay đổi một tệp tuần 3–4'
    fold_rows = []
    for week, frame in sorted(frames.items()):
        for fold, (fit, val) in enumerate(mp.cv_splits(frame), 1):
            identity = frame.iloc[val][mp.STUDENT_KEY + ['fold', mp.TARGET]].to_csv(index=False, lineterminator='\n')
            fold_rows.append(dict(week=week, fold=fold, n_fit=len(fit), n_val=len(val),
                                  n_students_fit=frame.iloc[fit]['id_student'].nunique(),
                                  n_students_val=frame.iloc[val]['id_student'].nunique(),
                                  student_overlap=0, validation_identity_sha256=hashlib.sha256(identity.encode()).hexdigest()))
    save_table(pd.DataFrame(fold_rows), '5_2_2_fold_audit')
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'imbalanced-learn',
                'matplotlib', 'nbformat', 'nbclient', 'ipykernel', 'threadpoolctl']
    environment = {p: importlib.metadata.version(p) for p in packages}
    dimensions = collected['folds'][['week', 'feature_set', 'fold', 'n_features_raw', 'n_features_transformed']]
    save_table(dimensions, '5_2_3_dimensions')
    manifest = dict(
        schema_version=1, notebook='logistic_regression.ipynb', python=platform.python_version(),
        environment=environment, seed=mp.SEED, labels=mp.LABELS, weeks=mp.WEEKS,
        model={'estimator': 'LogisticRegression', 'regularization': 'L2 (default)', **MODEL_PARAMS},
        feature_sets=FEATURE_SETS, scaling='StandardScaler on numeric original columns after impute/log1p; binary and One-Hot passthrough',
        cv='5 saved student folds; each OOF observation predicted exactly once', blas_threads=1,
        test_used_for_fit_or_evaluation=False, test_csv_parsed=False,
        baseline='Both DummyClassifier strategies rerun using modeling_pipeline.evaluate_cv on identical Train/folds',
        baseline_matches_week4=bool(baseline_audit['same_fold_sizes_and_metrics'].all()),
        n_logistic_fits=int(len(collected['folds'])), n_warnings=int(len(collected['warnings'])),
        sources={rel: value for rel, value in protected_before.items()
                 if rel.startswith('data/preprocessed/') or rel.startswith('data/modeling/') and '_train.csv' in rel
                 or rel == 'src/modeling_pipeline.py'},
        experiment_module_sha256=sha256(Path(__file__)),
        scientific_limit='Fixed feature selection used all Train labels before CV; exploratory validation only',
    )
    (TABLE_DIR / '5_3_1_experiment_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    text = conclusion(summary, delta, comparison)
    (ROOT / 'report' / '5_6_ket_luan.md').write_text(
        '# Tuần 5 — kết quả Logistic Regression\n\n' + text, encoding='utf-8')
    return integrity, manifest, text
