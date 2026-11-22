"""Kiểm tra độc lập báo cáo tuần 5 bằng OOF và công thức trên ma trận đếm.

Chạy: python oulad_project/src/validate_logistic_results.py từ thư mục cha.
Không huấn luyện lại và không đọc nội dung các file Test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import logistic_experiment as le
import modeling_pipeline as mp


def metrics_from_counts(cm):
    tp = cm.diagonal().astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=precision + recall != 0)
    result = dict(accuracy=tp.sum() / cm.sum(), f1_macro=f1.mean(), balanced_accuracy=recall.mean())
    for i, lab in enumerate(mp.LABELS):
        result.update({f'precision_{lab}': precision[i], f'recall_{lab}': recall[i],
                       f'f1_{lab}': f1[i], f'support_{lab}': support[i]})
    return result


def validate():
    tables = le.TABLE_DIR
    folds = pd.read_csv(tables / '5_3_3_logistic_cv_folds.csv', dtype={'feature_set': str})
    oof = pd.read_csv(tables / '5_3_3_oof_predictions.csv', dtype={'feature_set': str})
    summary = pd.read_csv(tables / '5_4_1_logistic_metrics_summary.csv', dtype={'feature_set': str})
    counts = pd.read_csv(tables / '5_4_3_confusion_counts.csv', dtype={'feature_set': str})
    columns = pd.read_csv(tables / '5_3_3_transformed_columns.csv', dtype={'feature_set': str})
    paired = pd.read_csv(tables / '5_5_2_paired_fold_delta.csv')
    n_checked, n_oof = 0, 0
    for week in mp.WEEKS:
        train = le.load_verified_train(week)
        for fs in ['23', '20']:
            obs = oof[(oof.week == week) & (oof.feature_set == fs)].sort_values('row_index')
            assert len(obs) == len(train)
            np.testing.assert_array_equal(obs.row_index, np.arange(len(train)))
            for col in mp.STUDENT_KEY + ['fold']:
                np.testing.assert_array_equal(obs[col], train[col])
            np.testing.assert_array_equal(obs.y_true, train[mp.TARGET])
            assert set(obs.y_pred) <= set(mp.LABELS)
            probabilities = obs[[f'probability_{lab}' for lab in mp.LABELS]].to_numpy()
            assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)
            np.testing.assert_array_equal(np.asarray(mp.LABELS)[probabilities.argmax(axis=1)], obs.y_pred)
            total = np.zeros((4, 4), dtype=int)
            for fold, (fit, val) in enumerate(mp.cv_splits(train), 1):
                part = obs[obs.fold == fold]
                assert set(part.row_index) == set(val)
                assert not set(train.iloc[fit].id_student) & set(part.id_student)
                cm = np.zeros((4, 4), dtype=int)
                for truth, pred in zip(part.y_true, part.y_pred):
                    cm[mp.LABELS.index(truth), mp.LABELS.index(pred)] += 1
                row = folds[(folds.week == week) & (folds.feature_set == fs) & (folds.fold == fold)].iloc[0]
                assert row.n_fit == len(fit) and row.n_val == len(val)
                for metric, value in metrics_from_counts(cm).items():
                    np.testing.assert_allclose(row[metric], value, rtol=0, atol=1e-12)
                actual_columns = columns[(columns.week == week) & (columns.feature_set == fs) & (columns.fold == fold)]
                assert len(actual_columns) == row.n_features_transformed
                assert actual_columns.name.is_unique
                total += cm
                n_checked += 1
            stored = counts[(counts.week == week) & (counts.feature_set == fs)].set_index('y_true')
            np.testing.assert_array_equal(stored.loc[mp.LABELS, mp.LABELS].to_numpy(), total)
            group = folds[(folds.week == week) & (folds.feature_set == fs)]
            aggregate = summary[(summary.week == week) & (summary.feature_set == fs)].iloc[0]
            for metric in le.METRICS:
                np.testing.assert_allclose(aggregate[f'{metric}_mean'], group[metric].mean(), atol=1e-12)
                np.testing.assert_allclose(aggregate[f'{metric}_std'], group[metric].std(ddof=1), atol=1e-12)
            n_oof += len(obs)
    a = folds[folds.feature_set == '20'].set_index(['week', 'fold']).sort_index()
    b = folds[folds.feature_set == '23'].set_index(['week', 'fold']).sort_index()
    observed_delta = paired.set_index(['week', 'fold']).sort_index()
    for metric in le.METRICS:
        np.testing.assert_allclose(observed_delta[f'delta_{metric}'], a[metric] - b[metric], atol=1e-12)
    # Kiểm tra thêm các bảng của ba trực quan so sánh, độc lập từ OOF/fold gốc.
    changes = pd.read_csv(tables / '5_5_2_oof_decision_changes.csv').set_index('week')
    overview = pd.read_csv(tables / '5_5_1_comparison_overview.csv').set_index('week')
    recall_delta = pd.read_csv(tables / '5_5_2_recall_delta_pp.csv').set_index('week')
    for week in mp.WEEKS:
        o23 = oof[(oof.week == week) & (oof.feature_set == '23')].sort_values('row_index')
        o20 = oof[(oof.week == week) & (oof.feature_set == '20')].sort_values('row_index')
        truth = o23.y_true.to_numpy()
        pred23, pred20 = o23.y_pred.to_numpy(), o20.y_pred.to_numpy()
        good23, good20 = pred23 == truth, pred20 == truth
        row = changes.loc[week]
        assert row.n_oof == len(o23)
        assert row.correct_23_wrong_20 == int((good23 & ~good20).sum())
        assert row.wrong_23_correct_20 == int((~good23 & good20).sum())
        assert row.same_prediction == int((pred23 == pred20).sum())
        assert row.different_predictions_both_wrong == int((~good23 & ~good20 & (pred23 != pred20)).sum())
        assert row.net_correct_20_minus_23 == int(good20.sum() - good23.sum())
        np.testing.assert_allclose(row.agreement_percent, 100 * (pred23 == pred20).mean(), atol=1e-12)
        np.testing.assert_allclose(row.pooled_accuracy_delta, good20.mean() - good23.mean(), atol=1e-12)
        d = observed_delta.loc[week]
        np.testing.assert_allclose(overview.loc[week, 'delta_f1'], d.delta_f1_macro.mean(), atol=1e-12)
        np.testing.assert_allclose(overview.loc[week, 'delta_f1_std'], d.delta_f1_macro.std(ddof=1), atol=1e-12)
        assert overview.loc[week, 'folds_20_higher'] == int(d.delta_f1_macro.gt(0).sum())
        assert overview.loc[week, 'folds_23_higher'] == int(d.delta_f1_macro.lt(0).sum())
        for lab in mp.LABELS:
            np.testing.assert_allclose(recall_delta.loc[week, lab], 100 * d[f'delta_recall_{lab}'].mean(), atol=1e-12)
    integrity = pd.read_csv(tables / '5_6_integrity.csv')
    for row in integrity.itertuples():
        assert row.unchanged and le.sha256(mp.ROOT / row.path) == row.sha256_before
    nb_path = mp.ROOT / 'logistic_regression.ipynb'
    import nbformat
    notebook = nbformat.read(nb_path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [c for c in notebook.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in code_cells)
    assert not [o for c in code_cells for o in c.outputs if o.output_type == 'error']
    n_figures = sum('image/png' in o.get('data', {}) for c in code_cells for o in c.outputs)
    assert n_figures == 7
    result = dict(status='passed', checked_logistic_folds=n_checked, checked_oof_rows=n_oof,
                  feature_comparison_tables_verified=True,
                  checked_confusion_matrices=10, inline_figures=n_figures,
                  existing_files_unchanged=len(integrity), test_csv_parsed=False,
                  method='Metrics recomputed from OOF count matrices without sklearn.metrics')
    (tables / '5_6_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    validate()
