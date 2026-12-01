"""Tuần 7: 50 lượt fit nhị phân trên Train và fold đã lưu, không đọc Test."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

_MPL_CACHE = Path(__file__).resolve().parents[1] / 'tmp' / 'week7_runtime' / 'matplotlib'
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(_MPL_CACHE))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import modeling_pipeline as mp

ROOT = mp.ROOT
TABLES = ROOT / 'report' / 'tables'
FIGURES = ROOT / 'report' / 'figures'
DATA = ROOT / 'data' / 'modeling' / 'feature_comparison'
LABEL_MAP = {'Pass': 0, 'Distinction': 0, 'Fail': 1, 'Withdrawn': 1}
MODELS = ['XGBoost', 'LightGBM']
METRICS = ['macro_f1', 'recall_risk', 'precision_risk', 'f1_risk',
           'balanced_accuracy', 'average_precision', 'accuracy', 'roc_auc']
FORBIDDEN = set(mp.STUDENT_KEY + ['fold', 'prediction_week', 'cutoff_day', 'final_result',
                                 'binary_target', 'split', 'date_unregistration', 'score'])
PARAMS = {
    'XGBoost': dict(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, objective='binary:logistic', eval_metric='logloss',
                    random_state=42, n_jobs=2, tree_method='hist'),
    'LightGBM': dict(n_estimators=200, learning_rate=0.05, num_leaves=31, max_depth=-1,
                     objective='binary', random_state=42, n_jobs=2, verbosity=-1,
                     deterministic=True, force_col_wise=True),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(value, name):
    check(name.startswith('7_') and Path(name).name == name, 'Tên đầu ra phải thuộc tuần 7')
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f'{name}.json').write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding='utf-8')


def save_table(frame, name):
    check(name.startswith('7_') and Path(name).name == name, 'Tên đầu ra phải thuộc tuần 7')
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.17g')


def map_binary_labels(labels):
    """Từ chối nhãn thiếu/lạ; giữ nguyên số dòng và index."""
    check(isinstance(labels, pd.Series), 'Nhãn phải là Series')
    check(not labels.isna().any(), 'final_result chứa nhãn thiếu')
    unknown = set(labels.unique()) - set(LABEL_MAP)
    check(not unknown, f'final_result chứa nhãn lạ: {unknown}')
    result = labels.map(LABEL_MAP).astype('int64').rename('binary_target')
    check(len(result) == len(labels) and result.index.equals(labels.index), 'Ánh xạ làm mất dòng')
    return result


def protected_snapshot():
    """Chỉ hash nguồn Train và hiện vật cũ; không mở CSV Test hay OULAD thô."""
    paths = [p for p in ROOT.glob('*.ipynb') if p.name != 'binary_risk_classification.ipynb']
    new_sources = {'binary_risk_experiment.py', 'validate_binary_risk_results.py',
                   'run_binary_risk_notebook.py'}
    paths += [p for p in (ROOT / 'src').glob('*.py') if p.name not in new_sources]
    paths += [p for p in (ROOT / 'report').rglob('*') if p.is_file() and
              not p.name.startswith('7_') and '__pycache__' not in p.parts]
    paths += [DATA / 'manifest.json', mp.FEATURE_MANIFEST_PATH, mp.ASSIGN_PATH,
              mp.PRE_DIR / 'split_manifest.json', mp.SELECTION_PATH,
              mp.MODEL_DATA_DIR / 'modeling_manifest.json']
    paths += list(DATA.glob('features_*/week*_train.csv'))
    paths += list(mp.MODEL_DATA_DIR.glob('week*_train.csv'))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}


def reference_check(path, expected):
    raw = path.read_bytes()
    lf = raw.replace(b'\r\n', b'\n')
    variants = {'exact': raw, 'LF': lf, 'CRLF': lf.replace(b'\n', b'\r\n')}
    match = next((key for key, value in variants.items()
                  if hashlib.sha256(value).hexdigest() == expected), None)
    check(match is not None, f'Hash nguồn không khớp manifest: {path}')
    return dict(path=path.relative_to(ROOT).as_posix(), expected_sha256=expected,
                actual_sha256=sha256(path), match=match)


def audit_inputs():
    """Xác minh schema, dtype, membership Train và fold mà không đọc Test."""
    fm = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    features = fm['feature_sets']['23']
    check(features == mp.ALL_FEATURES and len(features) == len(set(features)) == 23,
          'Danh sách 23 đặc trưng không nhất quán')
    check(not set(features) & FORBIDDEN, 'Metadata/nhãn trong X')
    check(fm['weeks'] == mp.WEEKS and fm['preprocessing_applied'] is False,
          'Cấu hình dữ liệu không phù hợp')
    split_manifest = json.loads((mp.PRE_DIR / 'split_manifest.json').read_text(encoding='utf-8'))
    hashes = [reference_check(mp.ASSIGN_PATH, split_manifest['assignment_sha256'])]
    assignment = mp.load_split_assignment()
    check(assignment.id_student.is_unique, 'Trùng sinh viên trong split_assignment')
    check(set(assignment.split) == {'train', 'test'}, 'Split không hợp lệ')
    train_assignment = assignment.loc[assignment.split.eq('train')].set_index('id_student').fold
    check(train_assignment.notna().all() and set(train_assignment) == set(range(1, 6)), 'Fold thiếu/lạ')
    check(assignment.loc[assignment.split.eq('test'), 'fold'].isna().all(), 'Test có fold')
    check(split_manifest['n_folds'] == 5 and split_manifest['random_state'] == 42,
          'Phương án chia gốc không phù hợp')
    for path in [mp.FEATURE_MANIFEST_PATH, ROOT / 'src' / 'modeling_pipeline.py']:
        hashes.append(reference_check(path, fm['source_sha256'][path.relative_to(ROOT).as_posix()]))
    frames, audits, folds, distributions, schemas = {}, [], [], [], []
    global_student_fold = {}
    for week in mp.WEEKS:
        entry = next(x for x in fm['files'] if x['week'] == week and x['feature_set'] == '23')
        path = DATA / entry['path']
        hashes.append(reference_check(path, entry['sha256']))
        df = pd.read_csv(path, dtype=mp.MODEL_DTYPES)
        check(df.shape == (entry['n_rows'], entry['n_columns']), f'Sai kích thước tuần {week}')
        check(df.id_student.nunique() == entry['n_students'], 'Sai số sinh viên')
        check(set(df.columns) == set(features + fm['metadata_columns'] + [mp.TARGET]), 'Sai schema')
        check(df[mp.STUDENT_KEY].notna().all().all() and not df[mp.STUDENT_KEY].duplicated().any(),
              'Khóa lượt học thiếu/trùng')
        check(df.prediction_week.eq(week).all() and df.cutoff_day.eq(week * 7 - 1).all(), 'Sai mốc')
        check(df.id_student.isin(train_assignment.index).all(), 'Có sinh viên ngoài Train')
        np.testing.assert_array_equal(df.fold, df.id_student.map(train_assignment))
        check(df.groupby('id_student').fold.nunique().eq(1).all(), 'Một sinh viên thuộc nhiều fold')
        # Đối chiếu bảng Train gốc, chỉ đọc Train, không dùng load_week_split (trả cả Test).
        original_path = mp.MODEL_DATA_DIR / f'week{week}_train.csv'
        hashes.append(reference_check(original_path, fm['source_sha256'][original_path.relative_to(ROOT).as_posix()]))
        original = pd.read_csv(original_path, dtype=mp.MODEL_DTYPES)
        # Bảng modeling gốc chỉ có 20 đặc trưng được chọn ở tuần 4.
        # Đối chiếu mọi cột chung; ba cột bổ sung được bảo đảm bởi hash bảng 23 cột.
        check(set(original.columns).issubset(df.columns), 'Schema Train gốc không phải tập con của bảng 23')
        pd.testing.assert_frame_equal(df[original.columns], original)
        y = map_binary_labels(df.final_result)
        check(set(y) == {0, 1}, 'Train thiếu một lớp')
        for column in features:
            series = df[column]
            if column in mp.CAT_COLS:
                check(series.notna().all() and series.isin(mp.CATEGORIES[column]).all(), f'Danh mục lạ: {column}')
            else:
                check(pd.api.types.is_numeric_dtype(series), f'Đặc trưng không phải số: {column}')
                check(not np.isinf(series.to_numpy(dtype=float)).any(), f'Inf: {column}')
                if column != 'late_submission_rate':
                    check(series.notna().all(), f'Thiếu ngoài quy ước: {column}')
                if column in mp.LOG_COLS:
                    check(series.ge(0).all(), f'Giá trị âm trước log1p: {column}')
            schemas.append(dict(prediction_week=week, feature=column, dtype=str(series.dtype),
                                missing_count=int(series.isna().sum())))
        seen = np.zeros(len(df), dtype=int)
        for fold, (fit, val) in enumerate(mp.cv_splits(df), 1):
            check(len(fit) > 0 and len(val) > 0, 'Fold rỗng')
            overlap = set(df.iloc[fit].id_student) & set(df.iloc[val].id_student)
            check(not overlap, 'Rò rỉ sinh viên giữa fit và validation')
            check(set(y.iloc[fit]) == set(y.iloc[val]) == {0, 1}, 'Fold thiếu lớp; dừng thay vì điền chỉ số')
            seen[val] += 1
            identity = df.iloc[val][mp.STUDENT_KEY + ['fold', mp.TARGET]].to_csv(index=False, lineterminator='\n')
            folds.append(dict(prediction_week=week, fold=fold, n_fit=len(fit), n_val=len(val),
                              student_overlap=0, validation_identity_sha256=hashlib.sha256(identity.encode()).hexdigest()))
        check((seen == 1).all(), 'Validation không bao phủ mỗi dòng đúng một lần')
        for student, fold in df[['id_student', 'fold']].drop_duplicates().itertuples(index=False, name=None):
            check(global_student_fold.setdefault(student, fold) == fold, 'Fold thay đổi giữa các mốc')
        for label, name in [(0, 'Non-risk'), (1, 'Risk')]:
            count = int(y.eq(label).sum())
            distributions.append(dict(prediction_week=week, binary_target=label, group=name,
                                      count=count, proportion=count / len(df), n_rows=len(df)))
        audits.append(dict(prediction_week=week, n_rows=len(df), n_students=df.id_student.nunique(),
                           n_features=23, matches_original_shared_train=True, original_folds=True,
                           unique_enrolments=True, no_student_overlap=True, validation_once=True))
        frames[week] = df
    for rows, name in [(audits, '7_2_train_audit'), (folds, '7_2_fold_audit'),
                       (distributions, '7_2_binary_label_distribution'), (schemas, '7_2_feature_schema'),
                       (hashes, '7_2_manifest_audit')]:
        save_table(pd.DataFrame(rows), name)
    return frames, features, pd.DataFrame(audits)


def build_model(name, features):
    check(name in MODELS and len(features) == 23 and not set(features) & FORBIDDEN, 'Cấu hình model sai')
    estimator = (XGBClassifier if name == 'XGBoost' else LGBMClassifier)(**PARAMS[name])
    return Pipeline([('prepare', mp.build_preprocessor(features)), ('clf', estimator)])


def calculate_metrics(truth, prediction, probability):
    check(set(np.unique(truth)) == {0, 1}, 'Không đủ hai lớp để tính các chỉ số')
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return dict(macro_f1=f1_score(truth, prediction, average='macro', labels=[0, 1], zero_division=0),
                recall_risk=float(recall[1]), precision_risk=float(precision[1]), f1_risk=float(f1[1]),
                balanced_accuracy=balanced_accuracy_score(truth, prediction),
                average_precision=average_precision_score(truth, probability),
                accuracy=accuracy_score(truth, prediction), roc_auc=roc_auc_score(truth, probability),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def evaluate_week(frame, week, features):
    X = frame[features].copy()
    y = map_binary_labels(frame.final_result)
    rows, predictions, checks, warning_rows = [], [], [], []
    splits = mp.cv_splits(frame)
    for name in MODELS:
        for fold, (fit, val) in enumerate(splits, 1):
            model = build_model(name, features)  # pipeline và estimator mới cho mỗi lượt
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                warnings.simplefilter('always')
                model.fit(X.iloc[fit], y.iloc[fit])
                fit_seconds = time.perf_counter() - start
                probabilities = model.predict_proba(X.iloc[val])
            for item in caught:
                warning_rows.append(dict(prediction_week=week, model=name, fold=fold,
                                         category=item.category.__name__, message=str(item.message)))
                warnings.warn(str(item.message), item.category, stacklevel=2)
            classes = np.asarray(model['clf'].classes_)
            np.testing.assert_array_equal(classes, [0, 1])
            check(probabilities.shape == (len(val), 2) and np.isfinite(probabilities).all(), 'Sai xác suất')
            check(((probabilities >= 0) & (probabilities <= 1)).all(), 'Xác suất ngoài [0,1]')
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
            probability = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
            pred = (probability >= 0.5).astype(int)
            prepare = model['prepare']
            transformed_names = list(prepare.get_feature_names_out())
            check(not set(transformed_names) & FORBIDDEN and len(set(transformed_names)) == len(transformed_names),
                  'Tên đặc trưng sau biến đổi sai')
            for indices in [fit, val]:
                transformed = prepare.transform(X.iloc[indices])
                check(isinstance(transformed, pd.DataFrame) and np.isfinite(transformed.to_numpy(dtype=float)).all(),
                      'Đầu ra dense chứa NaN/Inf hoặc sai kiểu')
            median = float(prepare.named_transformers_['impute'].statistics_[0])
            np.testing.assert_allclose(median, X.iloc[fit].late_submission_rate.median(), atol=1e-12, rtol=0)
            truth = y.iloc[val].to_numpy()
            rows.append(dict(prediction_week=week, model=name, fold=fold, n_fit=len(fit), n_val=len(val),
                             fit_seconds=fit_seconds, **calculate_metrics(truth, pred, probability)))
            out = frame.iloc[val][mp.STUDENT_KEY + ['final_result']].copy()
            out['prediction_week'], out['model'], out['fold'] = week, name, fold
            out['y_true'], out['y_pred'], out['risk_probability'] = truth, pred, probability
            predictions.append(out)
            checks.append(dict(prediction_week=week, model=name, fold=fold, n_input_features=len(features),
                               n_transformed_features=len(transformed_names), output_type='dense pandas.DataFrame',
                               imputer_fit_median=median, fit_only_preprocessing=True,
                               risk_probability_class=1, independent_fit=True,
                               transformed_columns=json.dumps(transformed_names)))
            print(f'week={week:2d} {name:8s} fold={fold}/5 macro-F1={rows[-1]["macro_f1"]:.4f} '
                  f'recall Risk={rows[-1]["recall_risk"]:.4f} fit={fit_seconds:.2f}s', flush=True)
    oof = pd.concat(predictions, ignore_index=True)
    check(not oof.duplicated(['model'] + mp.STUDENT_KEY).any(), 'OOF trùng lượt học')
    check(len(oof) == 2 * len(frame), 'OOF thiếu dòng')
    return dict(folds=pd.DataFrame(rows), oof=oof, checks=pd.DataFrame(checks),
                warnings=pd.DataFrame(warning_rows, columns=['prediction_week', 'model', 'fold', 'category', 'message']))


def run_pilot(frames, features):
    result = evaluate_week(frames[8], 8, features)
    save_table(result['folds'], '7_4_week8_pilot_folds')
    save_table(result['oof'], '7_4_week8_pilot_oof')
    write_json(dict(n_fits=10, n_oof=len(result['oof']), passed=True,
                    reused_in_full_run=True, threshold=0.5), '7_4_week8_pilot_checks')
    return result


def run_all(frames, features, pilot):
    """Tái sử dụng 10 fit pilot tuần 8; chỉ fit thêm 40 lượt, tổng 50."""
    results = [pilot]
    for week in mp.WEEKS:
        if week != 8:
            results.append(evaluate_week(frames[week], week, features))
    combined = {key: pd.concat([r[key] for r in results], ignore_index=True) for key in pilot}
    combined['folds'] = combined['folds'].sort_values(['prediction_week', 'model', 'fold']).reset_index(drop=True)
    for key, name in [('folds', '7_4_binary_cv_folds'), ('oof', '7_4_binary_oof_predictions'),
                      ('checks', '7_4_pipeline_checks'), ('warnings', '7_4_warnings')]:
        save_table(combined[key], name)
    check(len(combined['folds']) == 50, 'Không đủ 50 lượt fit')
    return combined


def summarize_results(result):
    folds, oof = result['folds'], result['oof']
    summary = folds.groupby(['prediction_week', 'model'])[METRICS].agg(['mean', 'std', 'count']).reset_index()
    summary.columns = ['_'.join(filter(None, column)) for column in summary.columns]
    save_table(summary, '7_5_binary_metrics_summary')
    pooled, per_class = [], []
    for (week, name), part in oof.groupby(['prediction_week', 'model']):
        pooled.append(dict(prediction_week=int(week), model=name, aggregation='pooled OOF',
                           **calculate_metrics(part.y_true, part.y_pred, part.risk_probability)))
    for (week, name, fold), part in oof.groupby(['prediction_week', 'model', 'fold']):
        p, r, f, support = precision_recall_fscore_support(part.y_true, part.y_pred, labels=[0, 1], zero_division=0)
        for label in [0, 1]:
            per_class.append(dict(prediction_week=int(week), model=name, fold=int(fold), label=label,
                                  group=['Non-risk', 'Risk'][label], precision=p[label], recall=r[label],
                                  f1=f[label], support=int(support[label])))
    pooled = pd.DataFrame(pooled)
    save_table(pooled, '7_5_binary_pooled_oof_metrics')
    save_table(pd.DataFrame(per_class), '7_5_binary_per_class_metrics')
    pc_summary = pd.DataFrame(per_class).groupby(['prediction_week', 'model', 'label', 'group'])[
        ['precision', 'recall', 'f1']].agg(['mean', 'std']).reset_index()
    pc_summary.columns = ['_'.join(filter(None, col)) for col in pc_summary.columns]
    save_table(pc_summary, '7_5_binary_per_class_summary')
    save_table(pooled[['prediction_week', 'model', 'tn', 'fp', 'fn', 'tp']], '7_5_binary_confusion_counts')
    xgb = folds[folds.model.eq('XGBoost')].set_index(['prediction_week', 'fold'])
    lgb = folds[folds.model.eq('LightGBM')].set_index(['prediction_week', 'fold'])
    delta = (lgb[METRICS] - xgb[METRICS]).reset_index()
    delta['direction'] = 'LightGBM minus XGBoost; same validation fold'
    save_table(delta, '7_6_paired_fold_deltas')
    comparison = delta.groupby('prediction_week')[METRICS].agg(['mean', 'std']).reset_index()
    comparison.columns = ['_'.join(filter(None, col)) for col in comparison.columns]
    comparison['direction'] = 'LightGBM minus XGBoost'
    save_table(comparison, '7_6_xgb_lgbm_comparison')
    return summary, pooled, comparison


def plot_results(summary, oof):
    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = {'XGBoost': '#2563a6', 'LightGBM': '#c15b25'}
    def lines(ax, metric, ylabel):
        for name in MODELS:
            part = summary[summary.model.eq(name)].sort_values('prediction_week')
            ax.errorbar(part.prediction_week, part[f'{metric}_mean'], yerr=part[f'{metric}_std'],
                        marker='o', capsize=4, color=colors[name], label=name)
        ax.set(xlabel='Tuần dự đoán', ylabel=ylabel, xticks=mp.WEEKS)
        ax.grid(alpha=0.2)
        ax.legend()
    for metric, ylabel, filename in [('macro_f1', 'Macro-F1', '7_5_macro_f1_comparison'),
                                      ('average_precision', 'Average Precision (Risk = 1)', '7_5_average_precision')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        lines(ax, metric, ylabel)
        ax.set_title('Trung bình 5 fold ± độ lệch chuẩn mẫu (ddof=1)')
        fig.tight_layout()
        fig.savefig(FIGURES / f'{filename}.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, ylabel in zip(axes, ['recall_risk', 'precision_risk'], ['Recall Risk', 'Precision Risk']):
        lines(ax, metric, ylabel)
    fig.suptitle('Ngưỡng 0,5; trung bình 5 fold ± độ lệch chuẩn mẫu')
    fig.tight_layout()
    fig.savefig(FIGURES / '7_5_risk_recall_precision.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for ax, name in zip(axes, MODELS):
        part = oof[oof.prediction_week.eq(8) & oof.model.eq(name)]
        counts = confusion_matrix(part.y_true, part.y_pred, labels=[0, 1])
        normalized = counts / counts.sum(axis=1, keepdims=True)
        picture = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{normalized[i,j]:.1%}\n(n={counts[i,j]:,})', ha='center', va='center',
                        color='white' if normalized[i,j] > 0.5 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['0: Non-risk', '1: Risk'],
               yticklabels=['0: Non-risk', '1: Risk'], xlabel='Nhãn dự đoán', ylabel='Nhãn thực tế', title=name)
    fig.colorbar(picture, ax=axes, label='Tỷ lệ theo hàng', shrink=0.8)
    fig.suptitle('Tuần 8 — OOF gộp, chuẩn hóa theo nhãn thực tế')
    fig.savefig(FIGURES / '7_5_confusion_matrices.png', dpi=160)
    plt.close(fig)


def conclusion_text(summary, pooled, comparison, audits):
    rows = []
    for week in mp.WEEKS:
        a = summary[summary.prediction_week.eq(week)].set_index('model')
        c = pooled[pooled.prediction_week.eq(week)].set_index('model')
        d = comparison.set_index('prediction_week').loc[week]
        winner = a.macro_f1_mean.idxmax()
        recall_winner = a.recall_risk_mean.idxmax()
        rows.append(f'- **Tuần {week}:** Macro-F1 XGBoost = {a.loc["XGBoost", "macro_f1_mean"]:.4f} '
                    f'± {a.loc["XGBoost", "macro_f1_std"]:.4f}; LightGBM = {a.loc["LightGBM", "macro_f1_mean"]:.4f} '
                    f'± {a.loc["LightGBM", "macro_f1_std"]:.4f}. {winner} cao hơn về Macro-F1; '
                    f'{recall_winner} cao hơn về Recall Risk. Chênh lệch Macro-F1 ghép cặp '
                    f'(LightGBM − XGBoost) = {d.macro_f1_mean:+.4f} ± {d.macro_f1_std:.4f}. '
                    f'Recall/Precision Risk XGBoost = {a.loc["XGBoost", "recall_risk_mean"]:.4f}/'
                    f'{a.loc["XGBoost", "precision_risk_mean"]:.4f}; LightGBM = '
                    f'{a.loc["LightGBM", "recall_risk_mean"]:.4f}/{a.loc["LightGBM", "precision_risk_mean"]:.4f}. '
                    f'OOF gộp: XGBoost FN={int(c.loc["XGBoost", "fn"])}, FP={int(c.loc["XGBoost", "fp"])}; '
                    f'LightGBM FN={int(c.loc["LightGBM", "fn"])}, FP={int(c.loc["LightGBM", "fp"])}. '
                    f'AP XGBoost/LightGBM = {a.loc["XGBoost", "average_precision_mean"]:.4f}/'
                    f'{a.loc["LightGBM", "average_precision_mean"]:.4f}.')
    early = summary[summary.prediction_week.isin([4, 8])].groupby('model')
    early_scores = early[['macro_f1_mean', 'recall_risk_mean', 'precision_risk_mean']].mean()
    candidate = early_scores.recall_risk_mean.idxmax()
    text = '\n\n'.join(rows)
    text += (f'\n\n**Ứng viên cảnh báo sớm:** ưu tiên {candidate} để đánh giá tiếp nếu mục tiêu là '
             f'Recall Risk tại tuần 4 và 8: trung bình mô tả hai mốc = '
             f'{early_scores.loc[candidate, "recall_risk_mean"]:.4f}, Precision Risk = '
             f'{early_scores.loc[candidate, "precision_risk_mean"]:.4f}, Macro-F1 = '
             f'{early_scores.loc[candidate, "macro_f1_mean"]:.4f}. Đây là đề xuất theo CV, chưa là mô hình cuối cùng. '
             'Cần cân nhắc số cảnh báo nhầm và nguồn lực hỗ trợ khi chốt tiêu chí. '
             'Trung bình hai mốc chỉ là mô tả, không xem các mốc là các mẫu độc lập.')
    text += (f'\n\n**Giới hạn:** đoàn hệ đang học thay đổi từ {int(audits.iloc[0].n_rows):,} lượt học ở tuần 4 '
             f'còn {int(audits.iloc[-1].n_rows):,} ở tuần 24; các lượt đã rút trước cutoff được loại theo '
             'quy tắc cũ. Không quy toàn bộ thay đổi hiệu năng cho lượng thông tin tăng lên. '
             'Độ lệch chuẩn trên 5 fold chỉ mô tả dao động; chưa kiểm định ý nghĩa thống kê, '
             'các tập fit chồng lấn nên các fold không độc lập. Giả định sẵn có dữ liệu nền, lịch hạn nộp '
             'và ngày rút học kế thừa feature_manifest. Kết quả nhị phân không so sánh trực tiếp '
             'Macro-F1 với LR/RF bốn lớp tuần 5–6. Test vẫn dành cho một lần đánh giá độc lập sau khi '
             'chốt mô hình, chỉ số và ngưỡng. Có thể nghiên cứu trọng số lớp hoặc ngưỡng bằng Train CV '
             'trong thí nghiệm riêng; chưa thực hiện trong lần này.')
    return text


def finalize_manifest(features, before, result, validation):
    after = protected_snapshot()
    check(before == after, 'Nguồn/hiện vật tuần cũ đã thay đổi')
    packages = ['xgboost', 'lightgbm', 'scikit-learn', 'numpy', 'pandas', 'scipy', 'matplotlib',
                'nbformat', 'nbclient', 'ipykernel', 'threadpoolctl']
    sources = [DATA / 'manifest.json', mp.FEATURE_MANIFEST_PATH, mp.ASSIGN_PATH,
               mp.PRE_DIR / 'split_manifest.json', ROOT / 'src' / 'modeling_pipeline.py',
               ROOT / 'src' / 'binary_risk_experiment.py', ROOT / 'src' / 'validate_binary_risk_results.py']
    sources += [DATA / 'features_23' / f'week{week}_train.csv' for week in mp.WEEKS]
    # JSON chuẩn không cho NaN: ghi rõ mặc định native missing của XGBoost dạng chuỗi.
    full_params = {name: build_model(name, features)['clf'].get_params() for name in MODELS}
    for params in full_params.values():
        for key, value in params.items():
            if isinstance(value, float) and np.isnan(value):
                params[key] = 'NaN (native missing-value sentinel)'
    manifest = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                    features=features, n_input_features=23, label_mapping=LABEL_MAP,
                    weeks=mp.WEEKS, seed=42, n_folds=5, threshold=0.5, n_fits=len(result['folds']),
                    pilot_fits=10, pilot_reused=True, additional_fits=40,
                    model_params=PARAMS, estimator_get_params=full_params,
                    preprocessing='modeling_pipeline.build_preprocessor(features); dense DataFrame; no scaler',
                    preprocessing_fit_scope='training portion of each saved fold only',
                    fold_source='data/preprocessed/split_assignment.csv; modeling_pipeline.cv_splits',
                    fold_stratification='original final_result (four classes); not re-stratified for binary target',
                    test_csv_parsed=False, test_used_for_fit_or_evaluation=False,
                    split_assignment_read='membership and fold only; no Test covariates/labels read',
                    summary_aggregation='arithmetic mean of five validation fold metrics; sample std ddof=1',
                    pooled_oof_metrics='separate 7_5_binary_pooled_oof_metrics.csv',
                    probability_class=1, confusion_labels=[0, 1], zero_division=0,
                    tuning=False, resampling=False, early_stopping=False, class_weighting=False,
                    environment=dict(python=platform.python_version(), platform=platform.platform(),
                                     packages={p: metadata.version(p) for p in packages}),
                    source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                    protected_files_before=before, protected_files_after=after,
                    original_sources_unchanged=True, checks=validation,
                    library_references=[
                        'https://xgboost.readthedocs.io/en/stable/python/python_api.html',
                        'https://lightgbm.readthedocs.io/en/stable/Parameters.html'],
                    parameter_notes='Baseline as requested; LightGBM adds deterministic=True, force_col_wise=True for CPU reproducibility.')
    write_json(manifest, '7_binary_experiment_manifest')
    return manifest
