"""層化 train/val 分割（純 numpy・torch 非依存。単体テスト対象）。

【なぜ random_split ではダメか】このプロジェクトのデータは「クラス数十 × 1 クラス
数本〜数十本」という少数構成になりがちで、一様ランダム分割だと val にクラスが
1 件も入らない（= そのクラスの検証が不可能になる）・train から消える（= 学習不能）
事故が普通に起きる。クラス毎に割合を確保する層化分割で防ぐ。

【将来の地雷（先に書き残す）】層化分割は「クリップが i.i.d.」を仮定している。
同一撮影セッションのクリップは照明・距離・体調が同じで強く相関するため、
複数セッション・複数話者のデータになったら **セッション（話者）単位で val を
切らないと精度を過大評価する**。その時はこの関数に groups 引数を足して
グループ単位分割へ拡張すること（docs/recording.md のファイル名規約が前提）。
"""

from __future__ import annotations

import numpy as np


def stratified_split_indices(labels, val_split: float = 0.2,
                             seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """クラス毎に val_split 割合を val へ確保する層化分割。

    - 2 件以上あるクラスは最低 1 件を val に入れる（val 側のクラス欠落を防ぐ）。
    - 1 件しかないクラスは丸ごと train に入れる（val に回すと train からそのクラスが
      消えて学習自体が不可能になる。「検証できない」より「学習できない」方が致命的）。
    - どのクラスも train 側に最低 1 件残す。

    labels: 各サンプルのクラス ID の並び（list / ndarray）。
    返り値: (train_idx, val_idx)。両方 int64 の ndarray で、互いに素・全体を被覆する。
    """
    labels = np.asarray(labels)
    if labels.size == 0:
        raise ValueError("labels が空です。")
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split は (0, 1) で指定してください: {val_split}")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    # np.unique はソート済みを返すので、seed が同じなら結果は完全に決定的。
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        if idx.size < 2:
            train_parts.append(idx)  # 1 件クラスは train へ（docstring 参照）
            continue
        # round ではなく「最低 1、最大 n-1」でクランプ。round だと n=2, split=0.2 で
        # n_val=0 になり val からクラスが欠ける。
        n_val = int(np.clip(round(idx.size * val_split), 1, idx.size - 1))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])

    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    # クラス順に並んだままだと DataLoader(shuffle=False) の val でクラスが固まる。
    # 実害は少ないが、バッチ内クラス偏りを避けるためここでも混ぜておく。
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx.astype(np.int64), val_idx.astype(np.int64)
