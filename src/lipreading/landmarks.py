"""口唇ランドマークの定義と正規化。

MediaPipe FaceMesh（468点）のうち唇周辺の点だけを使い、話者の顔の大きさ・
位置・傾き（ロール回転）に不変な特徴へ正規化する。映像そのものではなく
低次元の系列を学習に使う。

【特徴バージョンの履歴】
- v1: 平行移動 + スケール正規化のみ。docstring は「傾きに不変」を謳っていたが
      回転補正が実装されておらず、首の傾きがそのまま特徴に混入していた。
      さらに MediaPipe の正規化座標（x は幅で、y は高さで別々に割った値）を
      そのまま使っていたため、フレームのアスペクト比で形状が歪んでいた。
- v2: (2026-07-15) ロール回転正規化を追加し、入力をピクセル座標（等方座標系）
      前提に変更。学習済みモデル・実データが存在しない時点で変更した
      （公開後に変えると全データ再抽出+再学習になるため、今が唯一の変え時だった）。

【不変条件】特徴の定義（点の選択・正規化方法・座標系）を変えたら FEATURE_VERSION を
必ず上げること。extract が .npz に、train が checkpoint に埋め込み、dataset / infer /
eval が照合する。これを怠ると「旧特徴で作った npz を新モデルに食わせて精度が
静かに崩壊する」事故が検出できない。
"""

from __future__ import annotations

import numpy as np

# 特徴定義のバージョン。上の履歴コメント参照。変更時は必ずインクリメント。
FEATURE_VERSION = 2

# MediaPipe FaceMesh の唇ランドマーク（外輪郭＋内輪郭、計 40 点）。
LIP_LANDMARKS: list[int] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312, 311, 310, 415,
]

# 目尻（左右）: スケール正規化の基準（両目間距離）と、ロール回転補正の基準
# （両目を結ぶ線を水平に揃える）の両方に使う。
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263

NUM_LIP_POINTS = len(LIP_LANDMARKS)
FEATURE_DIM = NUM_LIP_POINTS * 2  # (x, y) × 点数

# 両目間距離がこれ未満なら数値的な縮退（ほぼ同一点）とみなし ValueError を投げる。
# 【v2 での方針変更（異モデルレビュー指摘の採用。2026-07-15）】v1 は縮退時に
# 「スケール補正なしの座標」を黙って返していたが、v2 でピクセル座標前提に変えた
# 結果、そのフォールバックは通常特徴（両目間距離=1 で ±0.3 程度）の数百倍の
# 外れ値を系列に静かに混入させるようになった。黙って壊れるより例外で落とし、
# フレームスキップの判断は呼び出し側（lip_feature_from_face_landmarks）が行う。
_DEGENERATE_EYE_DIST = 1e-6

# 実用上の最小両目間距離（フレーム幅比）。これ未満は検出破綻としてフレームを捨てる。
# 根拠: 両目間距離は顔幅の約 1/2.5。フレーム幅の 1% ということは顔がフレームの
# 2.5% 程度しかなく、その解像度では口形の識別は不可能（正常な撮影では起こらない）。
# 数値的には正常でも「意味のある特徴」にならないため、閾値はここで切る。
_MIN_EYE_DIST_FRAC = 0.01


def normalize_lip_points(points: np.ndarray, eye_l: np.ndarray, eye_r: np.ndarray) -> np.ndarray:
    """唇点を話者不変な座標へ正規化する。

    - 平行移動不変: 唇の重心を原点に。
    - ロール回転不変: 両目を結ぶベクトルが +x 方向（水平）になるよう回転。
      顔の傾き（首をかしげる等）が特徴に混入するのを防ぐ。ヨー/ピッチ
      （横向き・上下向き）は 2D ランドマークでは補正できないため対象外 —
      そこは撮影ガイドの「正面〜やや斜め」とデータ拡張でカバーする方針。
    - スケール不変: 両目間距離で割る。

    前提条件: 入力座標は等方な座標系（ピクセル座標など、x と y が同じ単位）で
    あること。MediaPipe の正規化座標 (0..1) を直接渡すとアスペクト比で歪み、
    回転・スケール補正が幾何的に正しくなくなる。呼び出し側は
    lip_feature_from_face_landmarks() を使うか、自前で width/height を掛けること。

    points: (NUM_LIP_POINTS, 2) のピクセル座標。
    eye_l, eye_r: (2,) の目尻座標（同じ座標系）。
    出力: shape (NUM_LIP_POINTS, 2) の float32。
    """
    centroid = points.mean(axis=0, keepdims=True)
    centered = points - centroid
    eye_vec = (eye_r - eye_l).astype(np.float64)  # 角度計算の精度のため float64
    scale = float(np.linalg.norm(eye_vec))
    if scale < _DEGENERATE_EYE_DIST:
        # 黙ってフォールバックしない（_DEGENERATE_EYE_DIST のコメント参照）。
        raise ValueError(f"両目間距離が縮退しています ({scale=})。このフレームは使えません。")
    # 目線ベクトルの向き (cosθ, sinθ)。R(-θ) を掛けて目線を水平に揃える。
    # 行ベクトル形式 (N,2) に対しては pts @ R(-θ).T を計算する。
    c, s = eye_vec / scale
    rot_t = np.array([[c, -s], [s, c]], dtype=np.float64)  # = R(-θ).T
    return ((centered @ rot_t) / scale).astype(np.float32)


def flatten_feature(norm_points: np.ndarray) -> np.ndarray:
    """(NUM_LIP_POINTS, 2) を (FEATURE_DIM,) に平坦化する。レイアウトは [x0, y0, x1, y1, ...]。

    このレイアウトは augment.py の異方性スケール（x=偶数列 / y=奇数列）が前提に
    しているので、変える場合はそちらも同時に直すこと。
    """
    return norm_points.reshape(-1).astype(np.float32)


def lip_feature_from_face_landmarks(landmarks, frame_w: int, frame_h: int) -> np.ndarray | None:
    """MediaPipe の landmark リスト + フレームサイズ → 1 フレーム分の特徴 (FEATURE_DIM,)。

    extract.py（動画一括）と infer.py（Web カメラ逐次）の両方がこれを使う。
    v1 では両者が同じ変換を別々に実装していて、片方だけ直して特徴がズレる
    危険があったため共通化した。

    返り値が None のフレームは「顔未検出」と同じ扱いで捨てること（縮退した検出
    結果から特徴を作ると外れ値が混入するため。_MIN_EYE_DIST_FRAC のコメント参照）。

    landmarks: mediapipe の NormalizedLandmark のリスト（.x / .y を持てば何でも良い。
               mediapipe 非依存にしてテスト可能にするための duck typing）。
    frame_w, frame_h: フレームのピクセルサイズ。正規化座標をピクセル座標
               （等方座標系）に戻すために必須。normalize_lip_points の前提条件を参照。
    """
    pts = np.array(
        [[landmarks[i].x * frame_w, landmarks[i].y * frame_h] for i in LIP_LANDMARKS],
        dtype=np.float32,
    )
    eye_l = np.array(
        [landmarks[LEFT_EYE_CORNER].x * frame_w, landmarks[LEFT_EYE_CORNER].y * frame_h],
        dtype=np.float32,
    )
    eye_r = np.array(
        [landmarks[RIGHT_EYE_CORNER].x * frame_w, landmarks[RIGHT_EYE_CORNER].y * frame_h],
        dtype=np.float32,
    )
    # ピクセル単位を知っているのはこの層だけなので、実用最小サイズの判定はここで行う
    # （normalize_lip_points は単位を知らない純関数として保つ）。
    if float(np.linalg.norm(eye_r - eye_l)) < _MIN_EYE_DIST_FRAC * frame_w:
        return None
    return flatten_feature(normalize_lip_points(pts, eye_l, eye_r))
