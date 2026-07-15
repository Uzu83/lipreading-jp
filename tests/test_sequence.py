"""torch/mediapipe 非依存の純粋ロジックのテスト（numpy のみ）。"""

from types import SimpleNamespace

import numpy as np
import pytest

from lipreading.landmarks import (
    FEATURE_DIM,
    LEFT_EYE_CORNER,
    NUM_LIP_POINTS,
    RIGHT_EYE_CORNER,
    flatten_feature,
    lip_feature_from_face_landmarks,
    normalize_lip_points,
)
from lipreading.sequence import resample_sequence


def test_normalize_is_translation_invariant():
    pts = np.random.rand(NUM_LIP_POINTS, 2).astype("float32")
    eye_l = np.array([0.3, 0.5], dtype="float32")
    eye_r = np.array([0.7, 0.5], dtype="float32")
    a = normalize_lip_points(pts, eye_l, eye_r)
    b = normalize_lip_points(pts + 5.0, eye_l + 5.0, eye_r + 5.0)
    assert np.allclose(a, b, atol=1e-5)


def test_normalize_is_scale_invariant():
    pts = np.random.rand(NUM_LIP_POINTS, 2).astype("float32")
    eye_l = np.array([0.4, 0.5], dtype="float32")
    eye_r = np.array([0.6, 0.5], dtype="float32")
    a = normalize_lip_points(pts, eye_l, eye_r)
    b = normalize_lip_points(pts * 3.0, eye_l * 3.0, eye_r * 3.0)
    assert np.allclose(a, b, atol=1e-5)


def test_normalize_is_rotation_invariant():
    # v2 で追加したロール回転正規化の検証: 顔全体（唇 + 両目）を任意の角度・
    # 任意の中心で回しても特徴が変わらないこと。
    rng = np.random.default_rng(0)
    pts = rng.random((NUM_LIP_POINTS, 2)).astype("float32")
    eye_l = np.array([0.3, 0.5], dtype="float32")
    eye_r = np.array([0.7, 0.6], dtype="float32")
    theta = 0.7  # 約 40 度。首をかしげる範囲を超える大きめの回転で検証
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype="float32")
    center = np.array([0.5, 0.5], dtype="float32")

    def rotate(p):
        return (p - center) @ rot.T + center

    a = normalize_lip_points(pts, eye_l, eye_r)
    b = normalize_lip_points(rotate(pts), rotate(eye_l), rotate(eye_r))
    assert np.allclose(a, b, atol=1e-5)


def test_normalize_degenerate_eyes_raises():
    # 両目が同一点（数値的縮退）は黙ってフォールバックせず例外で落とすこと。
    # v1 は補正なし座標を黙って返していたが、ピクセル座標前提の v2 では
    # それが数百倍の外れ値の静かな混入になるため方針変更した（landmarks.py 参照）。
    pts = np.random.rand(NUM_LIP_POINTS, 2).astype("float32")
    eye = np.array([0.5, 0.5], dtype="float32")
    with pytest.raises(ValueError, match="縮退"):
        normalize_lip_points(pts, eye, eye)


# ---- lip_feature_from_face_landmarks（正規化座標 → ピクセル座標の変換込みの経路） ----


def _fake_landmarks_px(rng: np.random.Generator) -> np.ndarray:
    """FaceMesh 468 点分のダミーピクセル座標（顔らしい範囲に収める）。

    唇 40 点はランダムで構わない（変換の一貫性だけを見るため）。目尻 2 点は
    現実的な両目間距離（200px ≒ フレーム幅の 10%）になるよう固定する。
    """
    pts = rng.uniform([800.0, 400.0], [1120.0, 700.0], size=(468, 2))
    pts[LEFT_EYE_CORNER] = [860.0, 480.0]
    pts[RIGHT_EYE_CORNER] = [1060.0, 470.0]
    return pts


def _to_landmarks(px: np.ndarray, w: int, h: int) -> list:
    """ピクセル座標 → MediaPipe 互換の正規化座標 landmark 列（duck typing）。"""
    return [SimpleNamespace(x=float(p[0]) / w, y=float(p[1]) / h) for p in px]


def test_lip_feature_is_invariant_to_frame_geometry():
    # 同じ「物理的な顔」（同一ピクセル座標）を異なるサイズ・アスペクト比のフレームに
    # 埋めても特徴が一致すること。frame_w/frame_h の掛け忘れ・取り違えを検出する
    # （アスペクト比が違うフレームを使わないと w/h 取り違えがすり抜ける）。
    px = _fake_landmarks_px(np.random.default_rng(0))
    a = lip_feature_from_face_landmarks(_to_landmarks(px, 1920, 1080), 1920, 1080)
    b = lip_feature_from_face_landmarks(_to_landmarks(px, 1200, 1100), 1200, 1100)
    assert a is not None and b is not None
    assert np.allclose(a, b, atol=1e-4)


def test_lip_feature_is_invariant_to_roll_rotation():
    # ピクセル座標 → 正規化までの全経路で、顔のロール回転に不変であること。
    px = _fake_landmarks_px(np.random.default_rng(1))
    theta = 0.3  # 約 17 度
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    center = np.array([960.0, 540.0])
    px_rot = (px - center) @ rot.T + center
    a = lip_feature_from_face_landmarks(_to_landmarks(px, 1920, 1080), 1920, 1080)
    b = lip_feature_from_face_landmarks(_to_landmarks(px_rot, 1920, 1080), 1920, 1080)
    assert np.allclose(a, b, atol=1e-4)


def test_lip_feature_degenerate_detection_returns_none():
    # 全点が同一点（両目間距離 0 = 検出破綻）は None（= フレームを捨てる合図）。
    px = np.full((468, 2), 500.0)
    out = lip_feature_from_face_landmarks(_to_landmarks(px, 1920, 1080), 1920, 1080)
    assert out is None


def test_feature_dim():
    pts = np.zeros((NUM_LIP_POINTS, 2), dtype="float32")
    assert flatten_feature(pts).shape[0] == FEATURE_DIM


def test_resample_up_and_down():
    up = resample_sequence(np.arange(10).reshape(5, 2).astype("float32"), 8)
    down = resample_sequence(np.arange(40).reshape(20, 2).astype("float32"), 8)
    assert up.shape == (8, 2)
    assert down.shape == (8, 2)


def test_resample_empty_returns_zeros():
    out = resample_sequence(np.zeros((0, FEATURE_DIM), dtype="float32"), 8)
    assert out.shape == (8, FEATURE_DIM)
    assert not out.any()


def test_resample_same_length_is_identity():
    seq = np.random.rand(8, FEATURE_DIM).astype("float32")
    assert np.array_equal(resample_sequence(seq, 8), seq)
