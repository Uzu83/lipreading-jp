"""augment.py のテスト（純 numpy。CI で実行される）。"""

import numpy as np

from lipreading.augment import (
    add_smooth_noise,
    anisotropic_scale,
    augment_sequence,
    random_time_trim,
)
from lipreading.landmarks import FEATURE_DIM


def _seq(t=40, d=FEATURE_DIM, seed=0):
    return np.random.default_rng(seed).random((t, d)).astype("float32")


def test_augment_does_not_mutate_input():
    seq = _seq()
    before = seq.copy()
    augment_sequence(seq, np.random.default_rng(1))
    assert np.array_equal(seq, before)


def test_augment_is_deterministic_with_same_seed():
    seq = _seq()
    a = augment_sequence(seq, np.random.default_rng(7))
    b = augment_sequence(seq, np.random.default_rng(7))
    assert a.shape == b.shape
    assert np.array_equal(a, b)


def test_augment_differs_across_seeds():
    seq = _seq()
    a = augment_sequence(seq, np.random.default_rng(1))
    b = augment_sequence(seq, np.random.default_rng(2))
    # 形が同じとは限らない（トリム量が違う）。同形なら中身が違うことを確認。
    assert a.shape != b.shape or not np.array_equal(a, b)


def test_smooth_noise_is_temporally_correlated():
    # 「滑らかさ」の検証: 加えたノイズの隣接フレーム差分は、ノイズ自体の
    # 標準偏差よりずっと小さいはず（i.i.d. ノイズなら同程度になる）。
    seq = np.zeros((64, FEATURE_DIM), dtype="float32")
    noise = add_smooth_noise(seq, np.random.default_rng(0), sigma=0.1, knot_every=8)
    frame_diff = np.abs(np.diff(noise, axis=0)).mean()
    assert frame_diff < 0.1 * 0.5  # sigma の半分未満なら十分滑らか


def test_anisotropic_scale_keeps_shape_and_scales_xy_separately():
    seq = np.ones((10, FEATURE_DIM), dtype="float32")
    out = anisotropic_scale(seq, np.random.default_rng(3), jitter=0.1)
    assert out.shape == seq.shape
    # x 列（偶数）と y 列（奇数）はそれぞれクリップ内で一定倍率。
    assert np.allclose(out[:, 0::2], out[0, 0])
    assert np.allclose(out[:, 1::2], out[0, 1])
    assert 0.9 <= out[0, 0] <= 1.1
    assert 0.9 <= out[0, 1] <= 1.1


def test_time_trim_respects_bounds():
    seq = _seq(t=40)
    for seed in range(20):
        out = random_time_trim(seq, np.random.default_rng(seed), max_trim_frac=0.15)
        # 片側最大 15% × 両側 → 最低でも 70% は残る。
        assert 28 <= out.shape[0] <= 40


def test_time_trim_short_sequences_survive():
    # 極端に短い系列（0〜3 フレーム）でも落ちず、最低長が守られること。
    for t in (0, 1, 2, 3):
        seq = np.zeros((t, FEATURE_DIM), dtype="float32")
        out = random_time_trim(seq, np.random.default_rng(0))
        if t <= 2:
            assert out.shape[0] == t  # 2 フレーム以下はトリムせずそのまま
        else:
            assert out.shape[0] >= 2


def test_augment_pipeline_output_is_float32():
    out = augment_sequence(_seq(), np.random.default_rng(0))
    assert out.dtype == np.float32
    assert out.shape[1] == FEATURE_DIM
