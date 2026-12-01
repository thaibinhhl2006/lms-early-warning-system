"""Kiểm chứng tuần 6 từ ma trận đếm OOF, không huấn luyện hoặc đọc Test.

Chạy từ thư mục cha: python oulad_project/src/validate_random_forest_results.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import modeling_pipeline as mp


def count_matrix(truth, prediction):
    """Đếm độc lập với sklearn.metrics; từ chối nhãn ngoài miền."""
    a = pd.Categorical(truth, categories=mp.LABELS).codes
    b = pd.Categorical(prediction, categories=mp.LABELS).codes
    assert (a >= 0).all() and (b >= 0).all()
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (a, b), 1)
    return cm


def metrics_from_counts(cm):
    tp = cm.diagonal().astype(float)
    actual, predicted = cm.sum(axis=1), cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(4), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(4), where=actual + predicted > 0)
    result = dict(accuracy=tp.sum() / cm.sum(), balanced_accuracy=recall.mean(), f1_macro=f1.mean())
    for i, label in enumerate(mp.LABELS):
        result.update({f'precision_{label}': precision[i], f'recall_{label}': recall[i],
                       f'f1_{label}': f1[i], f'support_{label}': int(actual[i])})
    return result


def verify_oof(folds, oof, frames, summary=None):
    """Kiểm tra toàn bộ quan sát, xác suất, fold, support và công thức chỉ số."""
    keys = ['week', 'feature_set', 'fold']
    expected = {(w, fs, k) for w in frames for fs in ['23', '20'] for k in range(1, 6)}
    assert set(map(tuple, folds[keys].to_numpy())) == expected
    assert len(folds) == len(expected) and not folds[keys].duplicated().any()
    assert set(oof.week) == set(frames) and set(oof.feature_set) == {'23', '20'}
    assert len(oof) == 2 * sum(len(pair['23']) for pair in frames.values())
    checked = 0
    for week, pair in frames.items():
        for fs, train in pair.items():
            obs = oof[(oof.week == week) & (oof.feature_set == fs)].sort_values('row_index')
            assert len(obs) == len(train) and not obs[mp.STUDENT_KEY].duplicated().any()
            np.testing.assert_array_equal(obs.row_index, np.arange(len(train)))
            for col in mp.STUDENT_KEY + ['fold']:
                np.testing.assert_array_equal(obs[col], train[col])
            np.testing.assert_array_equal(obs.y_true, train[mp.TARGET])
            probs = obs[[f'probability_{lab}' for lab in mp.LABELS]].to_numpy()
            assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
            np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-12)
            # sklearn dùng thứ tự classes_ (chữ cái) khi xác suất cực đại bằng nhau.
            alphabetic = sorted(mp.LABELS)
            ordered = obs[[f'probability_{lab}' for lab in alphabetic]].to_numpy()
            np.testing.assert_array_equal(np.asarray(alphabetic)[ordered.argmax(axis=1)], obs.y_pred)
            for fold, (fit, val) in enumerate(mp.cv_splits(train), 1):
                part = obs[obs.fold == fold]
                np.testing.assert_array_equal(np.sort(part.row_index), val)
                assert not set(train.iloc[fit].id_student) & set(part.id_student)
                row = folds[(folds.week == week) & (folds.feature_set == fs) & (folds.fold == fold)].iloc[0]
                assert row.n_fit == len(fit) and row.n_val == len(val)
                for metric, value in metrics_from_counts(count_matrix(part.y_true, part.y_pred)).items():
                    np.testing.assert_allclose(row[metric], value, rtol=0, atol=1e-12)
                checked += 1
    if summary is not None:
        metrics = [c for c in folds if c in metrics_from_counts(np.ones((4, 4), dtype=int))
                   and not c.startswith('support_')]
        assert len(summary) == len(frames) * 2
        assert not summary[['week', 'feature_set']].duplicated().any()
        for row in summary.itertuples(index=False):
            group = folds[(folds.week == row.week) & (folds.feature_set == row.feature_set)]
            for metric in metrics:
                np.testing.assert_allclose(getattr(row, f'{metric}_mean'), group[metric].mean(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(getattr(row, f'{metric}_std'), group[metric].std(ddof=1), rtol=0, atol=1e-12)
    return dict(checked_folds=checked, checked_oof_rows=len(oof), metrics_from_counts=True,
                one_oof_per_enrolment=True, probabilities_verified=True, student_overlap=0)


def validate(check_notebook=True):
    import nbformat
    import random_forest_experiment as rf

    frames, _, legacy = rf.audit_inputs(write=False)
    read = lambda name: pd.read_csv(rf.TABLE_DIR / f'{name}.csv', dtype={'feature_set': str})
    folds = read('6_3_random_forest_cv_folds')
    oof = read('6_3_random_forest_oof_predictions')
    summary = read('6_4_random_forest_summary')
    result = verify_oof(folds, oof, frames, summary)
    columns = read('6_3_transformed_columns')
    for row in folds.itertuples():
        names = columns[(columns.week == row.week) & (columns.feature_set == row.feature_set)
                        & (columns.fold == row.fold)].sort_values('position')
        assert len(names) == row.n_features_transformed and names.name.is_unique
        assert not set(names.name) & rf.FORBIDDEN
        assert row.n_features_raw == len(rf.FEATURE_SETS[row.feature_set])
        assert row.n_estimators_fitted == rf.MODEL_PARAMS['n_estimators']
        np.testing.assert_allclose(row.imputer_median, frames[row.week][row.feature_set].loc[
            lambda d: d.fold != row.fold, 'late_submission_rate'].median(), rtol=0, atol=1e-12)
        assert row.finite_fit and row.finite_validation
    # Tái tạo tất cả bảng suy ra từ fold và OOF gốc; không ghi báo cáo cũ.
    expected = rf.derived_tables(folds, oof, legacy)
    for name, frame in expected.items():
        actual = read(name)
        pd.testing.assert_frame_equal(actual, frame, check_dtype=False, rtol=0, atol=1e-12)
    # Tính độc lập chênh lệch từ các fold đã kiểm chứng, không dùng hàm paired_deltas.
    model_pairs = read('6_4_paired_model_delta').set_index(['week', 'feature_set', 'fold']).sort_index()
    model_aggregate = read('6_4_model_delta_summary').set_index(['week', 'feature_set'])
    feature_pairs = read('6_5_paired_feature_delta').set_index(['model', 'week', 'fold']).sort_index()
    feature_aggregate = read('6_5_feature_set_delta').set_index(['model', 'week'])
    a = folds.set_index(['week', 'feature_set', 'fold']).sort_index()
    b = legacy['folds'].set_index(['week', 'feature_set', 'fold']).sort_index()

    def check_aggregate(row, differences):
        for metric in rf.METRICS:
            values = differences[f'delta_{metric}'].to_numpy()
            for stat, value in [('mean', np.mean(values)), ('std', np.std(values, ddof=1)),
                                ('min', np.min(values)), ('max', np.max(values))]:
                np.testing.assert_allclose(row[f'delta_{metric}_{stat}'], value, rtol=0, atol=1e-12)
        values = differences.delta_f1_macro.to_numpy()
        assert row.positive_folds == np.count_nonzero(values > 0)
        assert row.negative_folds == np.count_nonzero(values < 0)
        assert row.tied_folds == np.count_nonzero(values == 0)

    for metric in rf.METRICS:
        np.testing.assert_allclose(model_pairs[f'delta_{metric}'], a[metric] - b[metric], rtol=0, atol=1e-12)
    for week in mp.WEEKS:
        for fs in ['23', '20']:
            check_aggregate(model_aggregate.loc[(week, fs)], model_pairs.loc[(week, fs)])
    for model, source in [('Logistic Regression', legacy['folds']), ('Random Forest', folds)]:
        for week in mp.WEEKS:
            left = source[(source.week == week) & (source.feature_set == '20')].set_index('fold').sort_index()
            right = source[(source.week == week) & (source.feature_set == '23')].set_index('fold').sort_index()
            observed = feature_pairs.loc[(model, week)]
            for metric in rf.METRICS:
                np.testing.assert_allclose(observed[f'delta_{metric}'], left[metric] - right[metric], rtol=0, atol=1e-12)
            check_aggregate(feature_aggregate.loc[(model, week)], observed)
    integrity = read('6_6_integrity')
    assert integrity.unchanged.all()
    assert all(rf.sha256(mp.ROOT / row.path) == row.sha256_before for row in integrity.itertuples())
    manifest = json.loads((rf.TABLE_DIR / '6_3_experiment_manifest.json').read_text(encoding='utf-8'))
    assert manifest['feature_sets'] == rf.FEATURE_SETS and manifest['model']['parameters'] == rf.MODEL_PARAMS
    assert manifest['n_random_forest_fits'] == 50 and manifest['pilot_fits_reused'] == 10
    assert manifest['n_logistic_fits'] == 0 and manifest['test_files_opened'] == []
    for rel, digest in manifest['sources'].items():
        assert rf.sha256(mp.ROOT / rel) == digest
    assert manifest['experiment_module_sha256'] == rf.sha256(rf.__file__)
    assert manifest['validation_module_sha256'] == rf.sha256(__file__)
    pilot = read('6_3_2_week8_pilot_folds')
    pd.testing.assert_frame_equal(pilot, folds[folds.week == 8].reset_index(drop=True), check_dtype=False)
    notebook = nbformat.read(mp.ROOT / 'random_forest.ipynb', as_version=4)
    nbformat.validate(notebook)
    result.update(status='passed', checked_confusion_matrices=20,
                  checked_derived_tables=len(expected), existing_files_unchanged=len(integrity),
                  independent_paired_deltas_verified=True,
                  test_files_opened=[], n_logistic_fits=0, notebook_checked=check_notebook)
    if check_notebook:
        code = [cell for cell in notebook.cells if cell.cell_type == 'code']
        assert all(cell.execution_count is not None for cell in code)
        assert not [o for cell in code for o in cell.outputs if o.output_type == 'error']
        figures = sum('image/png' in o.get('data', {}) for cell in code for o in cell.outputs)
        assert figures == 4
        result.update(executed_code_cells=len(code), inline_figures=figures)
    for name in ['6_4_macro_f1_comparison', '6_4_recall_comparison',
                 '6_4_confusion_matrices', '6_5_feature_set_comparison']:
        assert (rf.FIG_DIR / f'{name}.png').stat().st_size > 1000
    rf.write_json(result, '6_6_validation')
    return result


if __name__ == '__main__':
    print(json.dumps(validate(), ensure_ascii=False, indent=2))
