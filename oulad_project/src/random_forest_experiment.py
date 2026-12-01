"""Tuần 6: Random Forest trên Train/fold cố định, tái sử dụng kết quả tuần 5.

Không thay đổi module cũ; không có hàm tải Test hoặc huấn luyện Logistic Regression.
Notebook điều phối pilot tuần 8 rồi tái sử dụng 10 lượt fit khi mở rộng đủ 50 lượt.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

import modeling_pipeline as mp
from validate_random_forest_results import count_matrix, metrics_from_counts, verify_oof

ROOT = mp.ROOT
TABLE_DIR = ROOT / 'report' / 'tables'
FIG_DIR = ROOT / 'report' / 'figures'
DATA_DIR = ROOT / 'data' / 'modeling' / 'feature_comparison'
FEATURE_MANIFEST = json.loads((DATA_DIR / 'manifest.json').read_text(encoding='utf-8'))
FEATURE_SETS = FEATURE_MANIFEST['feature_sets']
METRICS = ['f1_macro', 'balanced_accuracy', 'accuracy'] + [
    f'{metric}_{label}' for label in mp.LABELS for metric in ['precision', 'recall', 'f1']]
FORBIDDEN = set(mp.STUDENT_KEY + ['fold', 'prediction_week', 'cutoff_day', mp.TARGET,
                                'split', 'date_unregistration', 'score'])
MODEL_PARAMS = dict(n_estimators=200, criterion='gini', max_depth=None, min_samples_split=2,
                    min_samples_leaf=1, max_features='sqrt', bootstrap=True, class_weight=None,
                    random_state=42, n_jobs=2)
MODELS = ['Logistic Regression', 'Random Forest']
COLORS = {'Logistic Regression': '#2563a6', 'Random Forest': '#d26930'}
LEGACY_FILES = ['5_3_3_logistic_cv_folds.csv', '5_3_3_oof_predictions.csv',
                '5_4_1_logistic_metrics_summary.csv', '5_4_2_dummy_folds.csv',
                '5_4_2_dummy_summary.csv', '5_5_2_feature_set_delta.csv',
                '5_3_1_experiment_manifest.json']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output_path(name, suffix, directory=TABLE_DIR):
    if not name.startswith('6_') or Path(name).name != name:
        raise ValueError('Chỉ xuất tên tệp tuần 6, không chứa đường dẫn')
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{name}.{suffix}'


def save_table(frame, name):
    frame.to_csv(output_path(name, 'csv'), index=False, encoding='utf-8-sig', float_format='%.17g')


def write_json(value, name):
    output_path(name, 'json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def protected_snapshot():
    """Hash tệp cũ trong phạm vi làm việc; không mở bất kỳ tệp *_test.csv nào."""
    paths = [p for p in ROOT.glob('*.ipynb') if p.name != 'random_forest.ipynb']
    paths += [p for p in (ROOT / 'src').glob('*.py')
              if p.name not in ['random_forest_experiment.py', 'validate_random_forest_results.py']]
    paths += [p for p in (ROOT / 'report').rglob('*') if p.is_file() and not p.name.startswith('6_')]
    paths += [DATA_DIR / 'manifest.json', mp.ASSIGN_PATH, mp.FEATURE_MANIFEST_PATH,
              mp.SELECTION_PATH, mp.PRE_DIR / 'split_manifest.json',
              mp.MODEL_DATA_DIR / 'modeling_manifest.json']
    paths += list(DATA_DIR.glob('features_*/week*_train.csv'))
    paths += list(mp.MODEL_DATA_DIR.glob('week*_train.csv'))
    assert not any('_test.csv' in p.name for p in paths)
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}


def _hash_reference(path, expected):
    raw = path.read_bytes()
    lf = raw.replace(b'\r\n', b'\n')
    variants = {'exact': raw, 'LF': lf, 'CRLF': lf.replace(b'\n', b'\r\n')}
    match = next((name for name, data in variants.items()
                  if hashlib.sha256(data).hexdigest() == expected), None)
    if match is None:
        raise ValueError(f'Nguồn thay đổi ngoài LF/CRLF: {path}')
    return dict(path=path.relative_to(ROOT).as_posix(), expected_sha256=expected,
                actual_sha256=hashlib.sha256(raw).hexdigest(), match=match)


def load_train(week, feature_set):
    if week not in mp.WEEKS or feature_set not in FEATURE_SETS:
        raise ValueError('Mốc hoặc bộ đặc trưng không hợp lệ')
    path = DATA_DIR / f'features_{feature_set}' / f'week{week}_train.csv'
    return pd.read_csv(path, dtype=mp.MODEL_DTYPES)


def summarize(folds, group=('week', 'feature_set')):
    out = folds.groupby(list(group), sort=True)[METRICS].agg(['mean', 'std']).reset_index()
    out.columns = ['_'.join(filter(None, c)) for c in out.columns]
    return out


def audit_inputs(write=True):
    """Nạp đúng 10 Train CSV, đối chiếu manifest và toàn bộ OOF tuần 5 trước fit."""
    fm = FEATURE_MANIFEST
    assert fm['labels'] == mp.LABELS and fm['weeks'] == mp.WEEKS and fm['seed'] == mp.SEED
    assert fm['preprocessing_applied'] is False and fm['test_exported'] is False
    assert fm['target_column'] == mp.TARGET
    for fs in ['23', '20']:
        assert len(FEATURE_SETS[fs]) == len(set(FEATURE_SETS[fs])) == int(fs)
        assert not set(FEATURE_SETS[fs]) & FORBIDDEN
    assert set(FEATURE_SETS['23']) - set(FEATURE_SETS['20']) == {
        'avg_clicks_per_day', 'imd_band_missing', 'gender'} == set(fm['removed_features'])
    assert FEATURE_SETS['23'] == mp.ALL_FEATURES and FEATURE_SETS['20'] == mp.load_selected_features()
    manifest = json.loads((TABLE_DIR / LEGACY_FILES[-1]).read_text(encoding='utf-8'))
    assert manifest['feature_sets'] == FEATURE_SETS and manifest['labels'] == mp.LABELS
    assert manifest['weeks'] == mp.WEEKS and manifest['seed'] == mp.SEED
    assert manifest['test_csv_parsed'] is False and manifest['n_logistic_fits'] == 50
    # Kiểm tra các nguồn thực sự dùng ở tuần 6; không nạp dữ liệu tích hợp hoặc Test.
    references = [(DATA_DIR / item['path'], item['sha256']) for item in fm['files']]
    source_paths = [ROOT / 'src' / 'modeling_pipeline.py', mp.ASSIGN_PATH,
                    mp.FEATURE_MANIFEST_PATH, mp.SELECTION_PATH]
    source_paths += list(mp.MODEL_DATA_DIR.glob('week*_train.csv'))
    for p in source_paths:
        rel = p.relative_to(ROOT).as_posix()
        references.append((p, fm['source_sha256'][rel]))
    for item in fm['files']:
        p = DATA_DIR / item['path']
        references.append((p, manifest['sources'][p.relative_to(ROOT).as_posix()]))
    assert len(fm['files']) == 10 and all(p.name.endswith('_train.csv') for p, _ in references[:10])
    hashes = pd.DataFrame([_hash_reference(p, digest) for p, digest in references])
    assignment = mp.load_split_assignment()
    assert assignment.id_student.is_unique
    train_assignment = assignment[assignment.split == 'train'].set_index('id_student')['fold']
    frames, audit, fold_audit = {}, [], []
    for week in mp.WEEKS:
        pair = {fs: load_train(week, fs) for fs in ['23', '20']}
        frames[week] = pair
        a, b = pair['23'], pair['20']
        for fs, df in pair.items():
            entry = next(x for x in fm['files'] if x['week'] == week and x['feature_set'] == fs)
            assert df.shape == (entry['n_rows'], entry['n_columns'])
            assert df.id_student.nunique() == entry['n_students']
            assert set(df.columns) == set(fm['metadata_columns'] + FEATURE_SETS[fs] + [mp.TARGET])
            assert not df[mp.STUDENT_KEY].duplicated().any() and df[mp.STUDENT_KEY].notna().all().all()
            assert df.prediction_week.eq(week).all() and df.cutoff_day.eq(week * 7 - 1).all()
            assert df[mp.TARGET].notna().all() and set(df[mp.TARGET]) == set(mp.LABELS)
            assert set(df.fold) == set(range(1, 6)) and df.groupby('id_student').fold.nunique().eq(1).all()
            assert df.id_student.isin(train_assignment.index).all()
            np.testing.assert_array_equal(df.fold, df.id_student.map(train_assignment))
        pd.testing.assert_frame_equal(a[b.columns], b)
        original = pd.read_csv(mp.MODEL_DATA_DIR / f'week{week}_train.csv', dtype=mp.MODEL_DTYPES)
        pd.testing.assert_frame_equal(b, original[b.columns])
        seen = np.zeros(len(a), dtype=int)
        for fold, (fit, val) in enumerate(mp.cv_splits(a), 1):
            assert len(fit) and len(val) and not set(a.iloc[fit].id_student) & set(a.iloc[val].id_student)
            assert set(a.iloc[fit][mp.TARGET]) == set(a.iloc[val][mp.TARGET]) == set(mp.LABELS)
            seen[val] += 1
            identity = a.iloc[val][mp.STUDENT_KEY + ['fold', mp.TARGET]].to_csv(index=False, lineterminator='\n')
            fold_audit.append(dict(week=week, fold=fold, n_fit=len(fit), n_val=len(val),
                                   student_overlap=0, validation_identity_sha256=hashlib.sha256(identity.encode()).hexdigest()))
        assert (seen == 1).all()
        audit.append(dict(week=week, n_rows=len(a), n_students=a.id_student.nunique(),
                          same_keys_labels_folds=True, shared_values_equal=True, removed_features_only=True,
                          matches_saved_train=True, **{f'support_{lab}': int(a[mp.TARGET].eq(lab).sum()) for lab in mp.LABELS}))
    read = lambda name: pd.read_csv(TABLE_DIR / name, dtype={'feature_set': str})
    legacy = dict(folds=read(LEGACY_FILES[0]), oof=read(LEGACY_FILES[1]), summary=read(LEGACY_FILES[2]),
                  dummy_folds=read(LEGACY_FILES[3]), dummy_summary=read(LEGACY_FILES[4]),
                  feature_delta=read(LEGACY_FILES[5]), manifest=manifest)
    checks = verify_oof(legacy['folds'], legacy['oof'], frames, legacy['summary'])
    # Dummy và LR phải có đúng cùng kích thước từng fold; tái sử dụng cả hai đối chứng.
    dummy = legacy['dummy_folds']
    assert len(dummy) == 50 and set(dummy.strategy) == {'most_frequent', 'stratified'}
    assert not dummy[['week', 'strategy', 'fold']].duplicated().any()
    sizes = legacy['folds'].query("feature_set == '20'")[['week', 'fold', 'n_fit', 'n_val']]
    merged = dummy.merge(sizes, on=['week', 'fold'], suffixes=('', '_lr'), validate='many_to_one')
    assert len(merged) == 50 and merged.n_fit.eq(merged.n_fit_lr).all() and merged.n_val.eq(merged.n_val_lr).all()
    pd.testing.assert_frame_equal(summarize(dummy, ('week', 'strategy')), legacy['dummy_summary'],
                                  check_dtype=False, rtol=0, atol=1e-12)
    legacy['checks'] = checks
    if write:
        save_table(hashes, '6_2_manifest_audit')
        save_table(pd.DataFrame(audit), '6_2_train_audit')
        save_table(pd.DataFrame(fold_audit), '6_2_fold_audit')
        write_json(checks, '6_2_logistic_reuse_audit')
    return frames, pd.DataFrame(audit), legacy


def build_random_forest(features):
    assert not set(features) & FORBIDDEN
    return Pipeline([('prepare', mp.build_preprocessor(features)),
                     ('clf', RandomForestClassifier(**MODEL_PARAMS))])


def evaluate_oof(frame, week, feature_set):
    features = FEATURE_SETS[feature_set]
    X, y = mp.make_xy(frame, features)
    assert list(X.columns) == features and not set(X.columns) & FORBIDDEN
    rows, predictions, column_rows, warning_rows = [], [], [], []
    for fold, (fit, val) in enumerate(mp.cv_splits(frame), 1):
        assert not set(frame.iloc[fit].id_student) & set(frame.iloc[val].id_student)
        model = build_random_forest(features)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always')
            model.fit(X.iloc[fit], y.iloc[fit])
        fit_seconds = time.perf_counter() - start
        warning_rows.extend(dict(week=week, feature_set=feature_set, fold=fold,
                                 category=w.category.__name__, message=str(w.message)) for w in caught)
        for item in caught:
            warnings.warn(str(item.message), item.category, stacklevel=2)
        prepare = model['prepare']
        for idx in [fit, val]:
            transformed = prepare.transform(X.iloc[idx])
            assert np.isfinite(transformed.to_numpy(dtype=float)).all(), 'NaN/Inf sau tiền xử lý'
        names = list(prepare.get_feature_names_out())
        assert len(names) == len(set(names)) and not set(names) & FORBIDDEN
        median = float(prepare.named_transformers_['impute'].statistics_[0])
        np.testing.assert_allclose(median, X.iloc[fit].late_submission_rate.median(), rtol=0, atol=1e-12)
        column_rows.extend(dict(week=week, feature_set=feature_set, fold=fold, position=i, name=name)
                           for i, name in enumerate(names))
        pred = model.predict(X.iloc[val]).astype(str)
        probs = model.predict_proba(X.iloc[val])
        truth = y.iloc[val].astype(str).to_numpy()
        p, r, f, support = precision_recall_fscore_support(truth, pred, labels=mp.LABELS, zero_division=0)
        row = dict(week=week, feature_set=feature_set, fold=fold, n_fit=len(fit), n_val=len(val),
                   n_features_raw=len(features), n_features_transformed=len(names), fit_seconds=fit_seconds,
                   n_estimators_fitted=len(model['clf'].estimators_), imputer_median=median,
                   finite_fit=True, finite_validation=True, n_warnings=len(caught),
                   accuracy=accuracy_score(truth, pred), balanced_accuracy=balanced_accuracy_score(truth, pred),
                   f1_macro=f1_score(truth, pred, labels=mp.LABELS, average='macro', zero_division=0))
        for i, label in enumerate(mp.LABELS):
            row.update({f'precision_{label}': p[i], f'recall_{label}': r[i], f'f1_{label}': f[i],
                        f'support_{label}': int(support[i])})
        for metric, value in metrics_from_counts(count_matrix(truth, pred)).items():
            np.testing.assert_allclose(row[metric], value, rtol=0, atol=1e-12)
        rows.append(row)
        obs = frame.iloc[val][mp.STUDENT_KEY].reset_index(drop=True)
        for name, value in [('row_index', val), ('fold', fold), ('feature_set', feature_set), ('week', week)]:
            obs.insert(0, name, value)
        obs['y_true'], obs['y_pred'] = truth, pred
        classes = list(model['clf'].classes_)
        for label in mp.LABELS:
            obs[f'probability_{label}'] = probs[:, classes.index(label)]
        predictions.append(obs)
        print(f'Tuần {week}, bộ {feature_set}, fold {fold}: Macro-F1={row["f1_macro"]:.4f}; '
              f'Recall Withdrawn={row["recall_Withdrawn"]:.4f}; fit {fit_seconds:.1f}s', flush=True)
    return dict(folds=pd.DataFrame(rows), oof=pd.concat(predictions, ignore_index=True).sort_values('row_index').reset_index(drop=True),
                columns=pd.DataFrame(column_rows), warnings=pd.DataFrame(warning_rows,
                    columns=['week', 'feature_set', 'fold', 'category', 'message']))


def collect_runs(runs):
    return {name: pd.concat([run[name] for run in runs.values()], ignore_index=True)
            for name in ['folds', 'oof', 'columns', 'warnings']}


def paired_deltas(left, right, keys):
    pair = left.merge(right, on=keys, suffixes=('_left', '_right'), validate='one_to_one', how='outer', indicator=True)
    assert pair['_merge'].eq('both').all()
    out = pair[keys].copy()
    for metric in METRICS:
        out[f'delta_{metric}'] = pair[f'{metric}_left'] - pair[f'{metric}_right']
    return out


def delta_summary(paired, group):
    cols = [f'delta_{m}' for m in METRICS]
    out = paired.groupby(group, sort=True)[cols].agg(['mean', 'std', 'min', 'max']).reset_index()
    out.columns = ['_'.join(filter(None, c)) for c in out.columns]
    signs = paired.groupby(group, sort=True).delta_f1_macro.agg(
        positive_folds=lambda x: int((x > 0).sum()), negative_folds=lambda x: int((x < 0).sum()),
        tied_folds=lambda x: int((x == 0).sum())).reset_index()
    return out.merge(signs, on=group, validate='one_to_one')


def derived_tables(folds, oof, legacy):
    summary = summarize(folds)
    lr_summary = legacy['summary'].assign(model=MODELS[0])
    comparison = pd.concat([lr_summary, summary.assign(model=MODELS[1])], ignore_index=True)
    delta = paired_deltas(folds, legacy['folds'], ['week', 'feature_set', 'fold'])
    feature_parts = []
    for model, data in [(MODELS[0], legacy['folds']), (MODELS[1], folds)]:
        part = paired_deltas(data.query("feature_set == '20'"), data.query("feature_set == '23'"), ['week', 'fold'])
        feature_parts.append(part.assign(model=model))
    feature_paired = pd.concat(feature_parts, ignore_index=True)
    feature_delta = delta_summary(feature_paired, ['model', 'week'])
    # Đối chiếu bảng chênh lệch LR tuần 5 bằng các fold gốc.
    old = feature_delta[feature_delta.model == MODELS[0]].set_index('week')
    stored = legacy['feature_delta'].set_index('week')
    for col in stored:
        np.testing.assert_allclose(old[col], stored[col], rtol=0, atol=1e-12)
    per_class, cm_rows, pooled, population, risk_errors = [], [], [], [], []
    for row in comparison.itertuples(index=False):
        for label in mp.LABELS:
            per_class.append(dict(model=row.model, week=row.week, feature_set=row.feature_set, label=label,
                **{f'{m}_{stat}': getattr(row, f'{m}_{label}_{stat}')
                   for m in ['precision', 'recall', 'f1'] for stat in ['mean', 'std']}))
    for model, data in [(MODELS[0], legacy['oof']), (MODELS[1], oof)]:
        for (week, fs), group in data.groupby(['week', 'feature_set'], sort=True):
            cm = count_matrix(group.y_true, group.y_pred)
            metrics = metrics_from_counts(cm)
            pooled.append(dict(model=model, week=week, feature_set=fs, n_oof=len(group),
                               **{f'pooled_oof_{m}': metrics[m] for m in METRICS}))
            for i, label in enumerate(mp.LABELS):
                cm_rows.append(dict(model=model, week=week, feature_set=fs, y_true=label,
                                    **{lab: int(cm[i, j]) for j, lab in enumerate(mp.LABELS)}))
                population.append(dict(model=model, week=week, feature_set=fs, label=label,
                                        n_actual=int(cm[i].sum()), n_predicted=int(cm[:, i].sum()),
                                        actual_share=cm[i].sum() / len(group), predicted_share=cm[:, i].sum() / len(group)))
                if label in ['Fail', 'Withdrawn']:
                    errors = cm[i].copy(); errors[i] = 0
                    j = int(errors.argmax())
                    risk_errors.append(dict(model=model, week=week, feature_set=fs, label=label,
                        n_actual=int(cm[i].sum()), n_missed=int(errors.sum()),
                        main_wrong_prediction=mp.LABELS[j] if errors.sum() else '',
                        main_wrong_count=int(errors[j]), main_wrong_share_of_actual=errors[j] / cm[i].sum()))
    per_class = pd.DataFrame(per_class)
    return {'6_4_random_forest_summary': summary, '6_4_model_comparison': comparison,
            '6_4_paired_model_delta': delta, '6_4_model_delta_summary': delta_summary(delta, ['week', 'feature_set']),
            '6_4_per_class_comparison': per_class,
            '6_4_recall_comparison': per_class[per_class.label.isin(['Fail', 'Withdrawn'])].reset_index(drop=True),
            '6_4_confusion_counts': pd.DataFrame(cm_rows), '6_4_pooled_oof_metrics': pd.DataFrame(pooled),
            '6_4_class_population': pd.DataFrame(population), '6_4_risk_confusions': pd.DataFrame(risk_errors),
            '6_4_dummy_reference': legacy['dummy_summary'].copy(),
            '6_5_paired_feature_delta': feature_paired, '6_5_feature_set_delta': feature_delta}


def export_results(collected, legacy):
    assert len(collected['folds']) == 50
    for name, key in [('6_3_random_forest_cv_folds', 'folds'), ('6_3_random_forest_oof_predictions', 'oof'),
                      ('6_3_transformed_columns', 'columns'), ('6_3_warnings', 'warnings')]:
        save_table(collected[key], name)
    tables = derived_tables(collected['folds'], collected['oof'], legacy)
    for name, frame in tables.items():
        save_table(frame, name)
    return tables


def save_figure(fig, name):
    fig.savefig(output_path(name, 'png', FIG_DIR), dpi=180, bbox_inches='tight', facecolor='white')
    return fig


def plot_macro(comparison, dummy):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout='constrained')
    for ax, fs in zip(axes, ['23', '20']):
        for model in MODELS:
            s = comparison[(comparison.feature_set == fs) & (comparison.model == model)].sort_values('week')
            ax.errorbar(s.week, s.f1_macro_mean, yerr=s.f1_macro_std, marker='o', capsize=3,
                        color=COLORS[model], label=model, linewidth=2)
        for strategy, style, color in [('most_frequent', ':', '#777777'), ('stratified', '--', '#458475')]:
            d = dummy[dummy.strategy == strategy].sort_values('week')
            ax.plot(d.week, d.f1_macro_mean, linestyle=style, color=color, label=f'Dummy: {strategy}')
        ax.set(xticks=mp.WEEKS, xlabel='Mốc dự đoán (tuần)', title=f'{fs} đặc trưng')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Macro-F1 trung bình ± ĐLC mẫu 5 fold')
    fig.suptitle('So sánh mô hình trên cùng Train và fold')
    return save_figure(fig, '6_4_macro_f1_comparison')


def plot_recall(comparison):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True, layout='constrained')
    for col, fs in enumerate(['23', '20']):
        for row, label in enumerate(['Fail', 'Withdrawn']):
            ax = axes[row, col]
            for model in MODELS:
                s = comparison[(comparison.feature_set == fs) & (comparison.model == model)].sort_values('week')
                ax.errorbar(s.week, s[f'recall_{label}_mean'], yerr=s[f'recall_{label}_std'],
                            color=COLORS[model], marker='o', capsize=3, label=model)
                if label == 'Withdrawn':
                    last = s[s.week == 24].iloc[0]
                    ax.annotate(f'{model.split()[0]}: {last[f"recall_{label}_mean"]:.3f}',
                                (24, last[f'recall_{label}_mean']), xytext=(-85, 8 if model == MODELS[1] else -14),
                                textcoords='offset points', fontsize=8, color=COLORS[model])
            ax.set(title=f'{label} · {fs} đặc trưng', xticks=mp.WEEKS, ylim=(-0.03, 1.02))
            ax.axhline(0, color='#777777', linewidth=.7)
            if col == 0: ax.set_ylabel('Recall trung bình ± ĐLC 5 fold')
            if row == 1: ax.set_xlabel('Mốc dự đoán (tuần)')
            ax.legend(fontsize=8)
    return save_figure(fig, '6_4_recall_comparison')


def plot_confusion(counts, week=8, feature_set='20'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for ax, model in zip(axes, MODELS):
        s = counts[(counts.week == week) & (counts.feature_set == feature_set) & (counts.model == model)]
        cm = s.set_index('y_true').loc[mp.LABELS, mp.LABELS].to_numpy()
        norm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{norm[i,j]:.1%}\n(n={cm[i,j]})', ha='center', va='center', fontsize=9,
                        color='white' if norm[i,j] > .5 else 'black')
        ax.set(xticks=range(4), yticks=range(4), xticklabels=mp.LABELS, yticklabels=mp.LABELS,
               xlabel='Nhãn dự đoán', ylabel='Nhãn thật', title=f'{model} · tuần {week} · bộ {feature_set}')
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=.8, label='Tỷ lệ theo nhãn thật (OOF gộp)')
    return save_figure(fig, '6_4_confusion_matrices')


def plot_features(paired):
    fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
    data = paired[paired.model == MODELS[1]]
    for fold, s in data.groupby('fold'):
        s = s.sort_values('week')
        ax.plot(s.week, s.delta_f1_macro, color='#999999', alpha=.5, linewidth=.9,
                label='Chênh lệch từng fold' if fold == 1 else None)
    for model, marker in [(MODELS[0], 's'), (MODELS[1], 'o')]:
        s = data if model == MODELS[1] else paired[paired.model == model]
        g = s.groupby('week').delta_f1_macro.agg(['mean', 'std'])
        ax.errorbar(g.index, g['mean'], yerr=g['std'], color=COLORS[model], marker=marker,
                    linewidth=2, capsize=4, label=f'{model}: trung bình ± ĐLC')
    ax.axhline(0, color='black', linewidth=1)
    ax.set(xticks=mp.WEEKS, xlabel='Mốc dự đoán (tuần)', ylabel='Δ Macro-F1 = bộ 20 − bộ 23',
           title='Ảnh hưởng của giảm ba đặc trưng, ghép cặp trên cùng fold')
    ax.legend(fontsize=8)
    return save_figure(fig, '6_5_feature_set_comparison')


def findings(tables, section):
    """Sinh nhận xét tiếng Việt bằng số liệu sau thực nghiệm, không điền kết quả giả."""
    comparison = tables['6_4_model_comparison']
    model_delta = tables['6_4_model_delta_summary']
    feature_delta = tables['6_5_feature_set_delta']
    lines = []
    if section in ['performance', 'conclusion']:
        if section == 'conclusion':
            lines.append('**Câu hỏi 1. Random Forest có cải thiện so với Logistic Regression tại các mốc không?**')
        lines.append('**Đối chiếu Bảng 6.4.1–6.4.2 và Hình 6.4 Macro-F1.**')
        for fs in ['23', '20']:
            s = model_delta[model_delta.feature_set == fs].sort_values('week')
            lines.append(f'Bộ {fs}: RF có Δ Macro-F1 (RF − LR) dương tại {int((s.delta_f1_macro_mean > 0).sum())}/5 mốc; '
                         f'khoảng chênh lệch trung bình [{s.delta_f1_macro_mean.min():+.4f}; {s.delta_f1_macro_mean.max():+.4f}].')
            for row in s.itertuples():
                lines.append(f'- Tuần {row.week}: Δ {row.delta_f1_macro_mean:+.4f} ± {row.delta_f1_macro_std:.4f}; '
                             f'{row.positive_folds}/5 fold dương, {row.negative_folds}/5 fold âm.')
        s = comparison[comparison.model == MODELS[1]]
        lines.append(f'ĐLC Macro-F1 của RF qua năm fold nằm trong [{s.f1_macro_std.min():.4f}; {s.f1_macro_std.max():.4f}]. '
                     'Đây là độ biến thiên mô tả; phần fit của các fold chồng lấp, nên ĐLC không phải khoảng tin cậy. '
                     'Chưa thực hiện kiểm định để khẳng định ý nghĩa thống kê.')
        dummy = tables['6_4_dummy_reference']
        gaps = s[['week', 'feature_set', 'f1_macro_mean']].merge(dummy[['week', 'strategy', 'f1_macro_mean']],
                    on='week', suffixes=('_rf', '_dummy'))
        gap = gaps.f1_macro_mean_rf - gaps.f1_macro_mean_dummy
        lines.append(f'So với hai đối chứng Dummy tuần 5, chênh lệch Macro-F1 nhỏ nhất của RF là {gap.min():+.4f}. '
                     'Các đối chứng được đọc lại từ kết quả cũ trên cùng kích thước fold.')
    if section in ['risk', 'conclusion']:
        if section == 'conclusion':
            lines.append('**Câu hỏi 2. RF có nhận diện Fail/Withdrawn tốt hơn và có đánh đổi Precision/Recall nào?**')
        lines.append('**Đối chiếu Bảng 6.4.3 và Hình Recall.** Các giá trị dưới đây là trung bình fold.')
        for fs in ['23', '20']:
            for week in [8, 24]:
                s = comparison[(comparison.week == week) & (comparison.feature_set == fs)].set_index('model')
                for label in ['Fail', 'Withdrawn']:
                    a, b = s.loc[MODELS[0]], s.loc[MODELS[1]]
                    lines.append(f'- Tuần {week}, bộ {fs}, {label}: Recall LR {a[f"recall_{label}_mean"]:.4f} → '
                        f'RF {b[f"recall_{label}_mean"]:.4f} (Δ {b[f"recall_{label}_mean"] - a[f"recall_{label}_mean"]:+.4f}); '
                        f'Precision {a[f"precision_{label}_mean"]:.4f} → {b[f"precision_{label}_mean"]:.4f}.')
        zero = comparison[comparison.recall_Withdrawn_mean == 0]
        for row in zero.itertuples():
            lines.append(f'**Recall Withdrawn = 0**: {row.model}, bộ {row.feature_set}, tuần {row.week}.')
        lines.append('Recall tăng đi kèm Precision giảm thể hiện thêm dự đoán dương sai; cần đọc đồng thời cả hai '
                     'cột trong bảng, không suy ra chất lượng cảnh báo chỉ từ Accuracy hoặc Macro-F1.')
    if section in ['confusion', 'conclusion']:
        lines.append('**Đối chiếu Hình ma trận tuần 8, bộ 20 và bảng lỗi OOF.**')
        errors = tables['6_4_risk_confusions']
        for week in [8, 24]:
            for row in errors[(errors.week == week) & (errors.feature_set == '20')].itertuples():
                lines.append(f'- Tuần {week}, {row.model}, {row.label}: bỏ sót {row.n_missed}/{row.n_actual}; '
                             f'nhầm nhiều nhất sang {row.main_wrong_prediction} ({row.main_wrong_count}, '
                             f'{row.main_wrong_share_of_actual:.1%} tổng lớp thật).')
        population = tables['6_4_class_population']
        for row in population[(population.week == 8) & (population.feature_set == '20')
                              & (population.label == 'Pass')].itertuples():
            lines.append(f'Tuần 8, {row.model}: Pass chiếm {row.actual_share:.1%} nhãn thật nhưng '
                         f'{row.predicted_share:.1%} dự đoán OOF. Phân bố dự đoán cần được đối chiếu với bỏ sót lớp nguy cơ.')
    if section in ['features', 'conclusion']:
        if section == 'conclusion':
            lines.append('**Câu hỏi 3. RF có củng cố quyết định chọn 23/20 đặc trưng từ tuần 5 không?**')
        lines.append('**Đối chiếu Bảng 6.5 và Hình chênh lệch đặc trưng (20 − 23).**')
        for row in feature_delta[feature_delta.model == MODELS[1]].itertuples():
            lr = feature_delta[(feature_delta.model == MODELS[0]) & (feature_delta.week == row.week)].iloc[0]
            agreement = 'cùng chiều' if np.sign(row.delta_f1_macro_mean) == np.sign(lr.delta_f1_macro_mean) else 'khác chiều'
            lines.append(f'- Tuần {row.week}: RF Δ Macro-F1 {row.delta_f1_macro_mean:+.4f} ± {row.delta_f1_macro_std:.4f}; '
                f'khoảng fold [{row.delta_f1_macro_min:+.4f}; {row.delta_f1_macro_max:+.4f}], '
                f'{row.positive_folds}/5 dương, {row.negative_folds}/5 âm; Δ Recall Fail {row.delta_recall_Fail_mean:+.4f}, '
                f'Withdrawn {row.delta_recall_Withdrawn_mean:+.4f}. LR Δ {lr.delta_f1_macro_mean:+.4f}: {agreement}.')
        lines.append('Giảm 3/23 đặc trưng tương ứng 13,04% đầu vào gốc. Kết luận chọn bộ đặc trưng phải gắn với '
                     'thuật toán và mức chấp nhận suy giảm; chưa xác định ngưỡng tương đương hay kiểm định tương đương. '
                     'Không khẳng định một bộ tốt hơn trong mọi trường hợp. Bộ 20 được chọn bằng nhãn của toàn Train '
                     'trước CV, vì vậy kiểm chứng này chưa độc lập hoàn toàn với bước chọn đặc trưng.')
    if section == 'conclusion':
        best = comparison[comparison.model == MODELS[1]].sort_values('f1_macro_mean', ascending=False).iloc[0]
        lines.append(f'**Hướng tuần 7.** Cấu hình RF cơ sở 200 cây có Macro-F1 cao nhất trong các cấu hình RF đang xét '
                     f'tại tuần {int(best.week)}, bộ {best.feature_set}: {best.f1_macro_mean:.4f}. '
                     'Mốc muộn không thay thế yêu cầu cảnh báo sớm. Cần nghiên cứu riêng tác động của xử lý mất cân bằng '
                     '(class_weight hoặc SMOTENC chỉ trong fold) và điều chỉnh mô hình có kiểm soát, '
                     'ưu tiên Recall Fail/Withdrawn cùng Precision và chi phí cảnh báo sai.')
        lines.append('**Giới hạn.** Chưa tối ưu siêu tham số, chưa có tiêu chuẩn Recall tối thiểu cho ứng dụng, '
                     'chưa kiểm định khác biệt thống kê, chưa kiểm tra công bằng nhóm và chưa đánh giá Test. '
                     'Quần thể Train thay đổi theo tuần nên xu hướng theo mốc còn chịu ảnh hưởng thành phần sinh viên. '
                     'Chưa chốt mô hình cuối cùng; Test được giữ nguyên cho đánh giá độc lập sau khi chốt quy trình.')
    return '\n\n'.join(lines)


def finalize(collected, legacy, protected_before):
    integrity = pd.DataFrame([dict(path=rel, sha256_before=digest, sha256_after=sha256(ROOT / rel),
                                   unchanged=digest == sha256(ROOT / rel)) for rel, digest in protected_before.items()])
    save_table(integrity, '6_6_integrity')
    assert integrity.unchanged.all(), 'Tệp cũ bị thay đổi'
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'nbformat', 'nbclient', 'ipykernel', 'threadpoolctl']
    sources = [DATA_DIR / 'manifest.json', mp.ASSIGN_PATH, mp.FEATURE_MANIFEST_PATH, mp.SELECTION_PATH,
               ROOT / 'src' / 'modeling_pipeline.py']
    sources += [DATA_DIR / item['path'] for item in FEATURE_MANIFEST['files']]
    sources += [TABLE_DIR / name for name in LEGACY_FILES]
    sources += list(mp.MODEL_DATA_DIR.glob('week*_train.csv'))
    manifest = dict(schema_version=1, notebook='random_forest.ipynb', python=platform.python_version(),
        platform=platform.platform(), environment={p: importlib.metadata.version(p) for p in packages},
        resources=dict(logical_cpus=os.cpu_count(), forest_jobs=MODEL_PARAMS['n_jobs'], native_threads=1),
        seed=mp.SEED, labels=mp.LABELS, weeks=mp.WEEKS, folds=list(range(1, 6)), feature_sets=FEATURE_SETS,
        model=dict(estimator='RandomForestClassifier', parameters=MODEL_PARAMS,
                   resolved_parameters=RandomForestClassifier(**MODEL_PARAMS).get_params()),
        preprocessing='mp.build_preprocessor(features); fitted separately on fit fold; no StandardScaler',
        cv='mp.cv_splits: saved student folds, unchanged', aggregation='fold mean and sample std (ddof=1); pooled OOF separate',
        n_random_forest_fits=len(collected['folds']), pilot_fits_reused=10, n_logistic_fits=0,
        n_warnings=len(collected['warnings']), test_files_opened=[],
        logistic_reuse_checks=legacy['checks'],
        checks=dict(same_rows_keys_labels_folds=True, shared_values_equal=True, student_overlap=0,
                    one_oof_per_enrolment=True, finite_after_preprocessing=True, imputer_fit_only_verified=True,
                    metrics_recomputed_from_counts=True, old_files_unchanged=True),
        sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
        experiment_module_sha256=sha256(__file__),
        validation_module_sha256=sha256(ROOT / 'src' / 'validate_random_forest_results.py'),
        scientific_limit='Fixed feature sets; 20 selected using all Train labels before CV; exploratory comparison, no independent Test')
    write_json(manifest, '6_3_experiment_manifest')
    return integrity, manifest
