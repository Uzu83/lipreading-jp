"""前処理済み .npz を読み込む PyTorch Dataset。

各クリップの (T, FEATURE_DIM) 系列を固定長 seq_len にリサンプルして返す。
不足はエッジパディング、超過は等間隔サンプリング。

【特徴バージョン照合】__getitem__ ではなく __init__ で全 .npz のバージョンを検査する。
遅延検査だと「学習が数 epoch 走ってから途中のファイルで死ぬ」「たまたま val にだけ
旧ファイルが混ざって精度だけが静かに崩れる」ため、起動時に全件・即死で弾く。
npz ヘッダ読みだけなので数千ファイルでも一瞬で終わる。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment_sequence
from .fsutil import visible_glob
from .landmarks import FEATURE_DIM, FEATURE_VERSION
from .sequence import resample_sequence

__all__ = ["LipDataset", "resample_sequence"]


class LipDataset(Dataset):
    """data/processed 以下の .npz と labels.json を読む。

    augment=True で学習時データ拡張（augment.py）を適用する。**val / 評価用の
    インスタンスでは必ず False にすること**（train.py は train 用と val 用で
    別インスタンスを作ることでこれを保証している）。
    """

    def __init__(self, root: str | Path, seq_len: int = 32,
                 augment: bool = False, aug_seed: int | None = None):
        self.root = Path(root)
        self.seq_len = seq_len
        self.augment = augment
        # rng はインスタンス専有。グローバル乱数だと他コードの乱数消費で再現性が壊れる。
        # 注意: DataLoader(num_workers>0) では worker 毎に rng が fork コピーされ
        # 同じ乱数列になる。現状 num_workers=0 運用なので問題ないが、並列化するなら
        # worker_init_fn で seed を割り直すこと。
        self._rng = np.random.default_rng(aug_seed)
        self.label_map: dict[str, int] = json.loads(
            (self.root / "labels.json").read_text(encoding="utf-8")
        )
        self.samples: list[tuple[Path, int]] = []
        for word, label in self.label_map.items():
            # visible_glob 必須: 素の pathlib.glob は macOS の AppleDouble（._*.npz、
            # 外付けドライブで自動生成）まで拾い、np.load がクラッシュする（fsutil.py 参照）。
            for npz in visible_glob(self.root / word, "*.npz"):
                self.samples.append((npz, label))
        self._validate_files()

    def _validate_files(self) -> None:
        """全 .npz のバージョンとスキーマを起動時に検査する（不正は即死）。

        バージョンだけでなく形状・有限値まで見る理由: 「version=2 だが次元が違う」
        「NaN 混入」は照合を通過すると後段で意味不明なクラッシュか、最悪 NaN のまま
        静かに学習が壊れるため。有限値チェックは feat 全体の読み込みを伴うが、
        __getitem__ が毎 epoch 同じものを読む以上、起動時 1 回の走査は誤差の範囲。
        """
        for path, _ in self.samples:
            with np.load(path) as npz:
                # v1 時代の .npz には version キーが無い → 1 とみなす。
                version = int(npz["version"]) if "version" in npz.files else 1
                if version != FEATURE_VERSION:
                    raise ValueError(
                        f"特徴バージョン不一致: {path} は v{version}、コードは v{FEATURE_VERSION}。"
                        f" 特徴定義が変わっています。`python -m lipreading.extract` で再抽出してください"
                        f"（経緯は landmarks.py のバージョン履歴コメント参照）。"
                    )
                if "feat" not in npz.files:
                    raise ValueError(f"不正な .npz（feat キーが無い）: {path}")
                feat = npz["feat"]
            if feat.ndim != 2 or feat.shape[1] != FEATURE_DIM:
                raise ValueError(
                    f"特徴の形状が不正: {path} は {feat.shape}、期待は (T, {FEATURE_DIM})。"
                )
            if not np.isfinite(feat).all():
                raise ValueError(f"特徴に NaN/inf が含まれます: {path}。再抽出してください。")

    @property
    def num_classes(self) -> int:
        return len(self.label_map)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[i]
        feat = np.load(path)["feat"]
        if self.augment:
            # リサンプルの前に掛ける（時間トリムが位相ずれとして効くのはリサンプル前だけ）。
            feat = augment_sequence(feat, self._rng)
        feat = resample_sequence(feat, self.seq_len)  # (seq_len, FEATURE_DIM)
        return torch.from_numpy(feat), label
