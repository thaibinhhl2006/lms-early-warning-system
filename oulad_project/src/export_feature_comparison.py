"""Xuất riêng hai bộ Train 23/20 đặc trưng, trước biến đổi, không thay đổi nguồn.

Chạy bằng môi trường dự án: python oulad_project/src/export_feature_comparison.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import logistic_experiment as le
import modeling_pipeline as mp

OUT = mp.MODEL_DATA_DIR / 'feature_comparison'
META = mp.STUDENT_KEY + ['prediction_week', 'cutoff_day', 'fold']


def export():
    # Chỉ đọc/ghi phần Train. Bản nguồn cũ được kiểm tra hash sau xuất.
    sources = [mp.FEATURE_MANIFEST_PATH, mp.SELECTION_PATH, mp.ASSIGN_PATH,
               mp.ROOT / 'src' / 'modeling_pipeline.py']
    sources += [p for w in mp.WEEKS for p in
                [mp.PRE_DIR / f'oulad_week{w}.csv', mp.modeling_path(w, 'train')]]
    before = {p.relative_to(mp.ROOT).as_posix(): le.sha256(p) for p in sources}
    assert not OUT.exists(), f'{OUT} đã tồn tại; không ghi đè bộ dữ liệu đã xuất.'
    assert set(le.FEATURE_SETS['23']) - set(le.FEATURE_SETS['20']) == le.DROPPED
    exports = []
    # Kiểm tra toàn bộ năm mốc trước khi tạo tệp xuất.
    frames = {week: le.load_verified_train(week) for week in mp.WEEKS}
    for feature_set, features in le.FEATURE_SETS.items():
        folder = OUT / f'features_{feature_set}'
        folder.mkdir(parents=True, exist_ok=True)
        for week, frame in frames.items():
            cols = META + features + [mp.TARGET]
            exported = frame[cols].copy()
            path = folder / f'week{week}_train.csv'
            exported.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')
            back = pd.read_csv(path)
            pd.testing.assert_frame_equal(exported.reset_index(drop=True), back,
                                          check_dtype=False, rtol=1e-12, atol=1e-12)
            # X chỉ chứa đúng danh sách đặc trưng, không có nhãn/ID/fold.
            X, y = mp.make_xy(back, features)
            assert len(X.columns) == int(feature_set) and y.notna().all()
            assert back.groupby('id_student')['fold'].nunique().eq(1).all()
            exports.append(dict(path=path.relative_to(OUT).as_posix(), week=week,
                                feature_set=feature_set, n_features=len(features),
                                n_rows=len(back), n_students=back.id_student.nunique(),
                                n_columns=len(cols), sha256=le.sha256(path)))
    for week in mp.WEEKS:
        a = pd.read_csv(OUT / 'features_23' / f'week{week}_train.csv')
        b = pd.read_csv(OUT / 'features_20' / f'week{week}_train.csv')
        pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(a['fold'], b['fold'])
    assert all(le.sha256(mp.ROOT / rel) == value for rel, value in before.items())
    manifest = dict(
        description='Hai bộ Train trước biến đổi cho so sánh Logistic Regression tuần 5',
        feature_sets=le.FEATURE_SETS, removed_features=sorted(le.DROPPED),
        metadata_columns=META, target_column=mp.TARGET, labels=mp.LABELS,
        weeks=mp.WEEKS, seed=mp.SEED, split='train only; original saved student folds',
        preprocessing_applied=False, test_exported=False,
        checks=dict(same_rows_keys_labels_folds=True, all_shared_values_equal=True,
                    matches_original_modeling_train=True, roundtrip_csv_verified=True,
                    original_sources_unchanged=True),
        source_sha256=before, files=exports,
    )
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(exports).to_csv(OUT / 'dataset_summary.csv', index=False, encoding='utf-8-sig')
    (OUT / 'README.md').write_text('''# Hai bộ dữ liệu so sánh 23 và 20 đặc trưng

Mỗi dòng là một lượt học. Các dòng được gán Train/fold theo `id_student` từ chương 4.
Hai bộ có cùng lượt học, thứ tự dòng, nhãn, fold và giá trị của các cột dùng chung.

| Thư mục | Đặc trưng đầu vào | Metadata | Nhãn | Tổng số cột CSV |
| --- | ---: | ---: | ---: | ---: |
| `features_23/` | 23 | 6 | 1 | 30 |
| `features_20/` | 20 | 6 | 1 | 27 |

Mỗi thư mục có `week4_train.csv`, `week8_train.csv`, `week12_train.csv`,
`week16_train.csv`, `week24_train.csv`. Đây chỉ là Train; Test vẫn giữ riêng ở vị trí cũ.

## Cách đọc cột

- Khóa lượt học: `code_module`, `code_presentation`, `id_student`.
- Metadata khác: `prediction_week`, `cutoff_day`, `fold`.
- Nhãn cần dự đoán: `final_result`.
- Đặc trưng đưa vào mô hình: lấy đúng danh sách `feature_sets` trong `manifest.json`.
- Bộ 20 bỏ `avg_clicks_per_day`, `imd_band_missing`, `gender` so với bộ 23.

**Giá trị trước biến đổi:** chưa One-Hot, điền thiếu, log1p hoặc StandardScaler.
Giá trị thiếu của `late_submission_rate` được giữ nguyên có chủ đích.
Pipeline sẽ thực hiện các phép biến đổi trong từng fold khi huấn luyện.
Không dùng toàn bộ 30/27 cột làm X: phải loại metadata và nhãn bằng `make_xy`.
Không tạo một bảng đã chuẩn hóa chung cho tất cả fold, vì trung vị/trung bình/độ lệch
chuẩn phải được học từ phần fit của từng fold.

## Ví dụ sử dụng từ thư mục oulad_project

```python
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, 'src')
import modeling_pipeline as mp
import logistic_experiment as le

folder = Path('data/modeling/feature_comparison')
manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
feature_set = '23'  # đổi thành '20' để đọc phương án còn lại
train = pd.read_csv(folder / f'features_{feature_set}/week8_train.csv')
X, y = mp.make_xy(train, manifest['feature_sets'][feature_set])
splits = mp.cv_splits(train)
model = le.build_logistic(manifest['feature_sets'][feature_set])
```

Các bản nguồn, notebook và báo cáo cũ được giữ nguyên. `dataset_summary.csv` liệt kê
quy mô từng tệp; `manifest.json` lưu vai trò cột, hash nguồn/đầu ra và trạng thái kiểm tra.
''', encoding='utf-8')
    print(pd.DataFrame(exports).drop(columns='sha256').to_string(index=False))
    print('PASS: cùng dòng, nhãn, fold; giá trị dùng chung khớp; nguồn giữ nguyên.')


if __name__ == '__main__':
    export()
