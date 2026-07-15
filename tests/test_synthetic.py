"""synthetic.py のテスト（純 numpy。CI で実行される）。

生成物のレイアウトが extract.py の出力互換であること（= dataset がそのまま
読める形であること）を、torch を使わずファイルレベルで確認する。
torch 込みの end-to-end は tests/test_train_smoke.py（ローカル/手動 CI のみ）。
"""

import json

import numpy as np

from lipreading.landmarks import FEATURE_DIM, FEATURE_VERSION
from lipreading.synthetic import synthetic_sequence, write_synthetic_dataset


def test_synthetic_sequence_shape_and_dtype():
    seq = synthetic_sequence(class_id=2, rng=np.random.default_rng(0), num_frames=30)
    assert seq.shape == (30, FEATURE_DIM)
    assert seq.dtype == np.float32
    assert np.isfinite(seq).all()


def test_classes_are_separable():
    # クラス 0 と 3 で系列の統計量が明確に違うこと（配線確認用データとしての前提）。
    rng = np.random.default_rng(0)
    a = synthetic_sequence(0, rng, num_frames=40)
    b = synthetic_sequence(3, rng, num_frames=40)
    # 横幅（rx）が違うので x 座標の分散が明確に異なるはず。
    assert np.abs(a[:, 0::2].std() - b[:, 0::2].std()) > 0.01


def test_write_dataset_layout_matches_extract_output(tmp_path):
    label_map = write_synthetic_dataset(tmp_path, num_classes=3, clips_per_class=4, seed=0)
    # labels.json のレイアウト
    on_disk = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    assert on_disk == label_map
    assert sorted(label_map.values()) == [0, 1, 2]
    # npz のレイアウト（feat + version。extract.py と同じ規約）
    for word in label_map:
        files = sorted((tmp_path / word).glob("*.npz"))
        assert len(files) == 4
        with np.load(files[0]) as npz:
            assert npz["feat"].shape[1] == FEATURE_DIM
            assert int(npz["version"]) == FEATURE_VERSION


def test_write_dataset_is_deterministic(tmp_path):
    write_synthetic_dataset(tmp_path / "a", num_classes=2, clips_per_class=2, seed=5)
    write_synthetic_dataset(tmp_path / "b", num_classes=2, clips_per_class=2, seed=5)
    fa = np.load(tmp_path / "a" / "word00" / "clip_000.npz")["feat"]
    fb = np.load(tmp_path / "b" / "word00" / "clip_000.npz")["feat"]
    assert np.array_equal(fa, fb)
