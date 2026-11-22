"""Xuất hai phương án sau tiền xử lý, fit riêng từng fold, không huấn luyện mô hình."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import logistic_experiment as le
import modeling_pipeline as mp

OUT = mp.MODEL_DATA_DIR / 'feature_comparison_processed'
META = mp.STUDENT_KEY + ['prediction_week', 'cutoff_day', 'fold']


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def export():
    assert not OUT.exists(), f'{OUT} đã tồn tại; không tự ghi đè.'
    sources = [mp.FEATURE_MANIFEST_PATH, mp.SELECTION_PATH, mp.ASSIGN_PATH,
               mp.ROOT / 'src' / 'modeling_pipeline.py',
               mp.ROOT / 'src' / 'logistic_experiment.py']
    sources += [p for w in mp.WEEKS for p in
                [mp.PRE_DIR / f'oulad_week{w}.csv', mp.modeling_path(w, 'train')]]
    sources += [p for p in (mp.MODEL_DATA_DIR / 'feature_comparison').rglob('*') if p.is_file()]
    before = {p.relative_to(mp.ROOT).as_posix(): le.sha256(p) for p in sources}
    frames = {week: le.load_verified_train(week) for week in mp.WEEKS}
    records, configs = [], []
    for week, frame in frames.items():
        coverage = {fs: np.zeros(len(frame), dtype=int) for fs in le.FEATURE_SETS}
        for fold, (fit, val) in enumerate(mp.cv_splits(frame), 1):
            assert not set(frame.iloc[fit].id_student) & set(frame.iloc[val].id_student)
            shared = {}
            for fs, features in le.FEATURE_SETS.items():
                X, _ = mp.make_xy(frame, features)
                # Bỏ bước clf: chỉ fit tiền xử lý và StandardScaler trên phần fit.
                pre = le.build_logistic(features)[:-1]
                matrices = {'fit': pre.fit_transform(X.iloc[fit]),
                            'validation': pre.transform(X.iloc[val])}
                names = list(pre.get_feature_names_out())
                assert matrices['fit'].columns.tolist() == matrices['validation'].columns.tolist() == names
                assert len(names) == len(set(names)) and not set(names) & set(META + [mp.TARGET])
                scale = pre['scale'].named_transformers_['numeric']
                scaled_names = pre['scale'].transformers_[0][2]
                prepared_fit = pre['prepare'].transform(X.iloc[fit])
                np.testing.assert_allclose(scale.mean_, prepared_fit[scaled_names].mean().to_numpy(), atol=1e-12)
                np.testing.assert_allclose(scale.var_, prepared_fit[scaled_names].var(ddof=0).to_numpy(), atol=1e-12)
                median = pre['prepare'].named_transformers_['impute'].statistics_
                np.testing.assert_allclose(median, [X.iloc[fit]['late_submission_rate'].median()])
                folder = OUT / f'features_{fs}' / f'week{week}' / f'fold{fold}'
                folder.mkdir(parents=True, exist_ok=True)
                config = dict(week=week, fold=fold, original_feature_count=len(features),
                              original_features=features, processed_feature_count=len(names),
                              processed_features=names, metadata_columns=META, target_column=mp.TARGET,
                              fit_rows=len(fit), validation_rows=len(val),
                              imputer_columns=['late_submission_rate'], imputer_medians=median.tolist(),
                              scaled_columns=list(scaled_names), scaler_mean=scale.mean_.tolist(),
                              scaler_variance=scale.var_.tolist(), scaler_scale=scale.scale_.tolist(),
                              scaler_fit_sample_count=int(scale.n_samples_seen_),
                              transformer_fit_scope='fit rows of this fold only')
                parameters_path = folder / 'transformer_parameters.json'
                write_json(parameters_path, config)
                configs.append(dict(week=week, fold=fold, feature_set=fs,
                                    parameters=parameters_path.relative_to(OUT).as_posix(),
                                    processed_features=names))
                for part, indices in [('fit', fit), ('validation', val)]:
                    transformed = matrices[part].reset_index(drop=True)
                    assert np.isfinite(transformed.to_numpy(dtype=float)).all()
                    # Cột One-Hot/cờ thiếu đi qua nguyên trạng; chỉ các cột chỉ định được scale.
                    unchanged = [c for c in names if c not in scaled_names]
                    assert np.isin(transformed[unchanged].to_numpy(dtype=float), [0, 1]).all()
                    metadata = frame.iloc[indices][META].reset_index(drop=True)
                    result = pd.concat([metadata, transformed,
                                        frame.iloc[indices][[mp.TARGET]].reset_index(drop=True)], axis=1)
                    path = folder / f'{part}.csv'
                    result.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')
                    back = pd.read_csv(path)
                    pd.testing.assert_frame_equal(result, back, check_dtype=False, rtol=1e-12, atol=1e-12)
                    assert not back[mp.STUDENT_KEY].duplicated().any()
                    assert set(back['fold']) == ({fold} if part == 'validation' else set(range(1, 6)) - {fold})
                    records.append(dict(path=path.relative_to(OUT).as_posix(), week=week, fold=fold,
                                        feature_set=fs, part=part, n_rows=len(result),
                                        n_students=metadata.id_student.nunique(), n_features=len(names),
                                        n_columns=len(result.columns), sha256=le.sha256(path)))
                    shared[(fs, part)] = result
                coverage[fs][val] += 1
                print(f'Tuần {week}, fold {fold}, bộ {fs}: {len(features)} → {len(names)} cột; '
                      f'fit={len(fit)}, validation={len(val)}; đã xuất và đọc lại kiểm tra.', flush=True)
            for part in ['fit', 'validation']:
                a, b = shared[('23', part)], shared[('20', part)]
                pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, rtol=1e-12, atol=1e-12)
        assert all((v == 1).all() for v in coverage.values())
    assert len(records) == 100
    assert all(le.sha256(mp.ROOT / p) == h for p, h in before.items())
    summary = pd.DataFrame(records)
    summary.to_csv(OUT / 'dataset_summary.csv', index=False, encoding='utf-8-sig')
    write_json(OUT / 'manifest.json', dict(
        description='Hai bộ sau One-Hot, điền thiếu, log1p và StandardScaler theo từng fold',
        weeks=mp.WEEKS, labels=mp.LABELS, feature_sets=le.FEATURE_SETS,
        metadata_columns=META, target_column=mp.TARGET, n_dataset_files=len(records),
        test_used=False, model_trained=False, source_sha256=before,
        checks=dict(original_files_unchanged=True, no_student_overlap=True, finite_values=True,
                    csv_roundtrip_verified=True, same_rows_labels_folds_between_feature_sets=True,
                    shared_processed_columns_equal=True, each_row_validated_once=True,
                    scaler_and_imputer_learned_from_fit_only=True),
        configurations=configs, files=records,
    ))
    (OUT / 'README.md').write_text('''# Hai bộ dữ liệu sau biến đổi — fit riêng từng fold

Đã thực hiện One-Hot, điền trung vị kèm cờ thiếu cho `late_submission_rate`,
log1p cho biến click, rồi StandardScaler cho các biến số. One-Hot và cờ nhị phân giữ nguyên.
Đây là đầu ra trước bước bộ phân loại; không huấn luyện lại Logistic Regression.

## Cấu trúc

```text
features_23/ hoặc features_20/
  week4/ hoặc week8/, week12/, week16/, week24/
    fold1/ đến fold5/
      fit.csv
      validation.csv
      transformer_parameters.json
```

Mỗi fold chỉ học trung vị, trung bình và độ lệch chuẩn từ `fit.csv` trước biến đổi;
các giá trị ấy được áp dụng nguyên cho validation của cùng fold.
Không có dữ liệu Test trong bộ xuất này.

## Cách đọc các cột

- 6 cột quản lý: `code_module`, `code_presentation`, `id_student`, `prediction_week`, `cutoff_day`, `fold`.
- Nhãn thật: `final_result`.
- Các cột còn lại là đầu vào số đã biến đổi. Đọc đúng danh sách `processed_features`
  trong `transformer_parameters.json`; không đưa ID, fold hoặc nhãn vào X.
- Bộ 23/20 gọi theo số đặc trưng gốc. Số cột đầu vào sau biến đổi đọc trong manifest,
  ở fold đầu tuần 8 lần lượt là 52/49; tổng số cột CSV tương ứng là 59/56.
- Giá trị số âm sau StandardScaler là bình thường: thấp hơn trung bình của phần fit.
- `fold` trong mỗi dòng vẫn là nhóm gốc của sinh viên. Thư mục `fold1/` nghĩa là
  lượt chạy dùng nhóm 1 để validation; file fit trong thư mục này chứa các nhóm 2–5.

## Sử dụng

```python
from pathlib import Path
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression

p = Path('data/modeling/feature_comparison_processed/features_20/week8/fold1')
info = json.loads((p / 'transformer_parameters.json').read_text(encoding='utf-8'))
fit = pd.read_csv(p / 'fit.csv')
validation = pd.read_csv(p / 'validation.csv')
columns = info['processed_features']
model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None, random_state=42)
model.fit(fit[columns], fit['final_result'])
prediction = model.predict(validation[columns])
```

Các file đã biến đổi: đưa trực tiếp vào bộ phân loại, không chạy lại One-Hot/log1p/Scaler.
Muốn kiểm định chéo phải lặp qua từng thư mục fold và dùng đúng cặp fit/validation của nó.
Không ghép tất cả file fit/validation thành một bảng để chia lại: cùng lượt học xuất hiện
trong nhiều file fit và các fold dùng tham số chuẩn hóa riêng.

Tổng cộng 100 file dữ liệu = 2 bộ × 5 tuần × 5 fold × 2 phần.
`dataset_summary.csv` ghi quy mô; `manifest.json` ghi hash, danh sách cột và các kiểm tra.
Các bộ trước biến đổi ở `../feature_comparison/` và các tệp cũ được giữ nguyên.
''', encoding='utf-8')
    print(f'PASS: {len(records)} file CSV; source unchanged; all checks passed.', flush=True)
    print(summary.groupby(['feature_set', 'part']).agg(files=('path', 'size'), rows=('n_rows', 'sum')))


if __name__ == '__main__':
    export()
