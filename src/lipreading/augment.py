"""学習時データ拡張（純 numpy・torch 非依存。単体テスト対象）。

少数データ（1 語あたり数十クリップ）の過学習対策。**学習時のみ**適用し、
val / 推論には絶対に掛けないこと（掛けると評価が拡張分布に対する評価になり、
実性能を測れなくなる）。適用は dataset.py の LipDataset(augment=True) が行う。

【設計判断の経緯（2026-07-15 異モデルレビューの指摘を採用）】
- ノイズはフレーム毎 i.i.d. ではなく**時間相関のある滑らかなノイズ**にした。
  i.i.d. ノイズは実データに存在しない「フレーム間のちらつき」を作るだけで、
  ランドマーク検出の実誤差（ゆっくりしたドリフト）に似ていないため。
- スケールジッタは一様ではなく**異方性（x/y 別）**にした。一様スケールは
  normalize_lip_points が両目間距離で既に消している変動の再導入にすぎず、
  推論時に決して現れない変動を学習することになる。x/y 別の伸縮は話者間の
  口のアスペクト比差（縦長の口・横長の口）を模しており、正規化では消えない。
- 時間トリムは「撮影開始・終了タイミングのブレ」（発話前後の無音区間の長さの
  ゆらぎ）を模す。dataset 側の固定長リサンプルの前に適用する前提。

各関数は rng (np.random.Generator) を必ず注入する（グローバル乱数を使うと
テストが非決定的になる）。入力配列は変更しない（コピーを返す）。
"""

from __future__ import annotations

import numpy as np


def add_smooth_noise(seq: np.ndarray, rng: np.random.Generator, sigma: float = 0.01,
                     knot_every: int = 8) -> np.ndarray:
    """時間相関のある滑らかなノイズを加える。

    knot_every フレーム毎にノイズ値（ノット）をサンプルし、間を線形補間する。
    これで「ゆっくり揺れる」ノイズになり、フレーム毎 i.i.d. のちらつきを避ける。

    sigma=0.01 の根拠: 正規化後の特徴は両目間距離=1 のスケールなので、唇の
    座標値はおおむね ±0.1〜0.3 に収まる。その数 % 程度の摂動が「検出誤差らしい」
    大きさ。これを大きく超えると口形そのものが壊れる。
    """
    t, d = seq.shape
    if t == 0:
        return seq.astype(np.float32).copy()
    # ノット数は最低 2（両端）。t が小さいときも成立するよう max で下駄を履かせる。
    k = max(2, t // knot_every + 1)
    knots = rng.normal(0.0, sigma, size=(k, d))
    # 各フレームのノット空間上の位置 → 隣接 2 ノットの線形補間（全次元ベクトル化）。
    pos = np.linspace(0.0, k - 1.0, num=t)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, k - 1)
    w = (pos - i0)[:, None]
    noise = knots[i0] * (1.0 - w) + knots[i1] * w
    return (seq + noise).astype(np.float32)


def anisotropic_scale(seq: np.ndarray, rng: np.random.Generator, jitter: float = 0.1) -> np.ndarray:
    """x / y を別々の倍率で伸縮する（クリップ内で一定）。

    flatten_feature のレイアウト [x0, y0, x1, y1, ...] を前提に、偶数列 = x、
    奇数列 = y として扱う。レイアウトを変えるならここも直すこと（landmarks.py 参照）。

    jitter=0.1 の根拠: 倍率 0.9〜1.1。話者間の口アスペクト比差として自然な範囲で、
    これ以上大きくすると「い」（横に引く）と「う」（すぼめる）のような
    アスペクト比自体が弁別特徴である語のラベルを壊しかねない。
    """
    sx = 1.0 + rng.uniform(-jitter, jitter)
    sy = 1.0 + rng.uniform(-jitter, jitter)
    out = seq.astype(np.float32).copy()
    out[:, 0::2] *= sx
    out[:, 1::2] *= sy
    return out


def random_time_trim(seq: np.ndarray, rng: np.random.Generator,
                     max_trim_frac: float = 0.15) -> np.ndarray:
    """先頭・末尾からランダムに数フレーム切り落とす（撮影タイミングのブレを模す）。

    dataset 側の固定長リサンプルの**前**に適用する前提（トリム後にリサンプルされる
    ことで時間方向の位相ずれとして効く）。発話の中身まで削らないよう、片側
    max_trim_frac（既定 15%）を上限とし、結果は最低 2 フレーム残す。
    """
    t = seq.shape[0]
    if t <= 2:
        return seq.astype(np.float32).copy()
    max_trim = int(t * max_trim_frac)
    head = int(rng.integers(0, max_trim + 1))
    tail = int(rng.integers(0, max_trim + 1))
    # 最低 2 フレーム残す。head 優先で削り、足りなければ tail を諦める。
    if t - head - tail < 2:
        tail = max(0, t - head - 2)
    return seq[head: t - tail if tail else t].astype(np.float32).copy()


def augment_sequence(seq: np.ndarray, rng: np.random.Generator, *,
                     noise_sigma: float = 0.01, scale_jitter: float = 0.1,
                     max_trim_frac: float = 0.15) -> np.ndarray:
    """学習用の拡張一式（トリム → 異方性スケール → 滑らかノイズ）。入力は変更しない。

    順序の理由: トリムは「生の系列」への操作なので最初。ノイズは最後に足さないと
    スケール倍率がノイズ量まで変えてしまい、strength パラメータの意味が濁る。

    強度は configs/base.yaml から渡せる（実データを見る前に細かく作り込んでも
    有効範囲を判断できないため、まず小さく実装して強度は設定に逃がす方針）。
    """
    out = random_time_trim(seq, rng, max_trim_frac=max_trim_frac)
    out = anisotropic_scale(out, rng, jitter=scale_jitter)
    out = add_smooth_noise(out, rng, sigma=noise_sigma)
    return out
