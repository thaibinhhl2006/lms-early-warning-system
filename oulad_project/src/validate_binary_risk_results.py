"""Đối chiếu độc lập CSV OOF, chỉ số, fold, bảng tổng hợp và nguồn tuần cũ."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import binary_risk_experiment as br


def independent_metrics(truth, prediction, probability):
    """Tính từ số đếm và thứ hạng, không gọi hàm chấm điểm của thí nghiệm."""
    truth, prediction, probability = map(np.asarray, (truth, prediction, probability))
    tn = int(((truth == 0) & (prediction == 0)).sum())
    fp = int(((truth == 0) & (prediction == 1)).sum())
    fn = int(((truth == 1) & (prediction == 0)).sum())
    tp = int(((truth == 1) & (prediction == 1)).sum())
    divide = lambda a, b: a / b if b else 0.0
    p0, p1 = divide(tn, tn + fn), divide(tp, tp + fp)
    r0, r1 = divide(tn, tn + fp), divide(tp, tp + fn)
    f0, f1 = divide(2 * tn, 2 * tn + fp + fn), divide(2 * tp, 2 * tp + fp + fn)
    order = np.argsort(-probability, kind='stable')
    sorted_y, sorted_p = truth[order], probability[order]
    # AP non interpolée, gộp các xác suất bằng nhau tại cùng threshold.
    ends = np.r_[np.flatnonzero(np.diff(sorted_p)), len(sorted_p) - 1]
    cumulative_tp = np.cumsum(sorted_y)[ends]
    precision = cumulative_tp / (ends + 1)
    ap = np.sum(np.diff(np.r_[0, cumulative_tp]) * precision) / truth.sum()
    n_pos, n_neg = int(truth.sum()), int((truth == 0).sum())
    ranks = rankdata(probability, method='average')
    auc = (ranks[truth == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return dict(macro_f1=(f0 + f1) / 2, recall_risk=r1, precision_risk=p1, f1_risk=f1,
                balanced_accuracy=(r0 + r1) / 2, average_precision=float(ap),
                accuracy=(tn + tp) / len(truth), roc_auc=float(auc), tn=tn, fp=fp, fn=fn, tp=tp), [
                    dict(precision=p0, recall=r0, f1=f0, support=tn + fp),
                    dict(precision=p1, recall=r1, f1=f1, support=tp + fn)]


def self_test():
    """Các trường hợp lỗi có chủ ý và chỉ số trên ví dụ biết trước đáp án."""
    labels = pd.Series(['Pass', 'Distinction', 'Fail', 'Withdrawn'], index=[9, 4, 2, 7])
    mapped = br.map_binary_labels(labels)
    np.testing.assert_array_equal(mapped, [0, 0, 1, 1])
    br.check(mapped.index.equals(labels.index), 'Mapping mất index')
    for bad in [pd.Series(['Pass', None]), pd.Series(['Fail', 'unknown']), pd.Series(['pass'])]:
        try:
            br.map_binary_labels(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Không từ chối nhãn thiếu/lạ')
    for probability in [np.array([0.1, 0.4, 0.35, 0.8]), np.array([0.5, 0.5, 0.5, 0.5]),
                        np.array([0.1, 0.2, 0.9, 0.8])]:
        truth = np.array([0, 0, 1, 1])
        pred = (probability >= 0.5).astype(int)
        actual = br.calculate_metrics(truth, pred, probability)
        expected, _ = independent_metrics(truth, pred, probability)
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
    br.check(br.calculate_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])['macro_f1'] == 1,
             'Sai điểm cho dự đoán hoàn hảo')
    return dict(label_mapping=True, invalid_and_missing_labels_rejected=True,
                independent_metrics_including_probability_ties=True)


def validate(frames=None, features=None, require_manifest=False):
    unit_checks = self_test()
    if frames is None:
        frames, features, _ = br.audit_inputs()
    br.check(len(features) == 23 and not set(features) & br.FORBIDDEN, 'Sai X')
    read = lambda name: pd.read_csv(br.TABLES / f'{name}.csv', float_precision='round_trip')
    folds = read('7_4_binary_cv_folds')
    oof = read('7_4_binary_oof_predictions')
    summary = read('7_5_binary_metrics_summary')
    per_class = read('7_5_binary_per_class_metrics')
    pooled = read('7_5_binary_pooled_oof_metrics')
    pipeline = read('7_4_pipeline_checks')
    br.check(len(folds) == len(pipeline) == 50 and len(summary) == len(pooled) == 10 and len(per_class) == 100,
             'Sai số dòng bảng kết quả')
    keys = ['prediction_week', 'model', 'fold']
    br.check(not folds.duplicated(keys).any() and not pipeline.duplicated(keys).any(), 'Trùng lượt fit')
    br.check(pipeline.fit_only_preprocessing.all() and pipeline.independent_fit.all() and
             pipeline.n_input_features.eq(23).all() and pipeline.risk_probability_class.eq(1).all(), 'Pipeline sai')
    br.check(set(oof.model) == set(br.MODELS) and set(oof.prediction_week) == set(br.mp.WEEKS), 'Thiếu model/mốc')
    br.check(oof[br.mp.STUDENT_KEY].notna().all().all(), 'OOF thiếu khóa')
    br.check(not oof.duplicated(['prediction_week', 'model'] + br.mp.STUDENT_KEY).any(), 'OOF trùng')
    br.check(np.isfinite(oof.risk_probability).all() and oof.risk_probability.between(0, 1).all(), 'Xác suất sai')
    np.testing.assert_array_equal(oof.y_pred, oof.risk_probability.ge(0.5).astype(int))
    np.testing.assert_array_equal(oof.y_true, br.map_binary_labels(oof.final_result))
    recomputed = []
    for week in br.mp.WEEKS:
        frame = frames[week]
        for name in br.MODELS:
            part = oof[oof.prediction_week.eq(week) & oof.model.eq(name)]
            expected = frame[br.mp.STUDENT_KEY + ['fold', 'final_result']].copy()
            expected['y_true'] = br.map_binary_labels(frame.final_result)
            joined = expected.merge(part, on=br.mp.STUDENT_KEY, how='outer', suffixes=('_source', ''),
                                    validate='one_to_one', indicator=True)
            br.check(len(joined) == len(frame) and joined['_merge'].eq('both').all(), 'OOF mất/thừa dòng')
            for column in ['fold', 'final_result', 'y_true']:
                br.check(joined[column].eq(joined[f'{column}_source']).all(), 'OOF nhãn/fold không khớp')
            metrics, _ = independent_metrics(part.y_true, part.y_pred, part.risk_probability)
            saved = pooled[pooled.prediction_week.eq(week) & pooled.model.eq(name)].iloc[0]
            for key, value in metrics.items():
                np.testing.assert_allclose(saved[key], value, rtol=0, atol=1e-12)
            for fold, (fit, val) in enumerate(br.mp.cv_splits(frame), 1):
                validation = part[part.fold.eq(fold)]
                br.check(len(validation) == len(val), 'Sai kích thước validation')
                br.check(not set(frame.iloc[fit].id_student) & set(validation.id_student), 'Leakage sinh viên')
                metrics, class_metrics = independent_metrics(validation.y_true, validation.y_pred,
                                                              validation.risk_probability)
                saved = folds[folds.prediction_week.eq(week) & folds.model.eq(name) & folds.fold.eq(fold)].iloc[0]
                br.check(saved.n_fit == len(fit) and saved.n_val == len(val), 'Sai n_fit/n_val')
                for key, value in metrics.items():
                    np.testing.assert_allclose(saved[key], value, rtol=0, atol=1e-12)
                recomputed.append(dict(prediction_week=week, model=name, fold=fold, **metrics))
                for label in [0, 1]:
                    item = per_class[per_class.prediction_week.eq(week) & per_class.model.eq(name) &
                                     per_class.fold.eq(fold) & per_class.label.eq(label)].iloc[0]
                    for key, value in class_metrics[label].items():
                        np.testing.assert_allclose(item[key], value, rtol=0, atol=1e-12)
    recomputed = pd.DataFrame(recomputed)
    expected_summary = recomputed.groupby(['prediction_week', 'model'])[br.METRICS].agg(['mean', 'std', 'count']).reset_index()
    expected_summary.columns = ['_'.join(filter(None, c)) for c in expected_summary.columns]
    pd.testing.assert_frame_equal(summary, expected_summary, check_dtype=False, rtol=0, atol=1e-12)
    expected_delta = (recomputed[recomputed.model.eq('LightGBM')].set_index(['prediction_week', 'fold'])[br.METRICS]
                      - recomputed[recomputed.model.eq('XGBoost')].set_index(['prediction_week', 'fold'])[br.METRICS]).reset_index()
    saved_delta = read('7_6_paired_fold_deltas')
    pd.testing.assert_frame_equal(saved_delta[expected_delta.columns], expected_delta, check_dtype=False, rtol=0, atol=1e-12)
    expected_comparison = expected_delta.groupby('prediction_week')[br.METRICS].agg(['mean', 'std']).reset_index()
    expected_comparison.columns = ['_'.join(filter(None, c)) for c in expected_comparison.columns]
    pd.testing.assert_frame_equal(read('7_6_xgb_lgbm_comparison')[expected_comparison.columns], expected_comparison,
                                  check_dtype=False, rtol=0, atol=1e-12)
    counts = read('7_5_binary_confusion_counts')
    pd.testing.assert_frame_equal(counts, pooled[counts.columns], check_dtype=False, rtol=0, atol=0)
    # Pilot được giữ nguyên trong kết quả đủ 50 fit.
    for name, full in [('folds', folds), ('oof', oof)]:
        pilot = read(f'7_4_week8_pilot_{name}')
        actual = full[full.prediction_week.eq(8)]
        sort = ['model', 'fold'] + (br.mp.STUDENT_KEY if name == 'oof' else [])
        pd.testing.assert_frame_equal(pilot.sort_values(sort).reset_index(drop=True),
                                      actual.sort_values(sort).reset_index(drop=True),
                                      check_dtype=False, rtol=0, atol=0)
    figures = ['7_5_macro_f1_comparison', '7_5_risk_recall_precision', '7_5_confusion_matrices', '7_5_average_precision']
    for name in figures:
        br.check((br.FIGURES / f'{name}.png').stat().st_size > 10000, 'Thiếu biểu đồ')
    report = dict(passed=True, n_fits=50, n_oof=len(oof), n_feature_columns=23,
                  label_tests=unit_checks, original_student_folds=True, student_overlap=0,
                  complete_unique_oof=True, probabilities_valid=True, threshold=0.5,
                  independent_metric_recalculation=True, confusion_counts_verified=True,
                  sample_std_ddof=1, paired_deltas_verified=True, pilot_reuse_verified=True,
                  all_required_figures_present=True, test_csv_parsed=False)
    if require_manifest:
        manifest = json.loads((br.TABLES / '7_binary_experiment_manifest.json').read_text(encoding='utf-8'))
        br.check(manifest['protected_files_before'] == manifest['protected_files_after'] == br.protected_snapshot(),
                 'Tệp cũ thay đổi')
        for path, digest in manifest['source_sha256'].items():
            br.check(br.sha256(br.ROOT / path) == digest, f'Nguồn thay đổi: {path}')
        br.check(manifest['n_fits'] == 50 and not manifest['test_csv_parsed'], 'Manifest sai')
        report['protected_files_unchanged'] = len(manifest['protected_files_before'])
        report['manifest_source_hashes_verified'] = True
    br.write_json(report, '7_binary_validation')
    return report


if __name__ == '__main__':
    print(json.dumps(validate(require_manifest=True), ensure_ascii=False, indent=2))
