"""パイプライン検証用の合成ランドマーク系列生成（純 numpy・torch 非依存）。

**これは配線確認のためのデータであり、実性能の指標には一切ならない。**
クラス毎に開閉周波数・振幅・横伸びが異なる「口の開閉」を模した系列を生成し、
extract.py の出力と同じレイアウト（data/<word>/<clip>.npz + labels.json）で書き出す。

用途:
1. 実映像を撮る前に extract 以外の全段（dataset → train → eval → infer の系列処理）が
   壊れていないことを end-to-end で確認する（tests/test_train_smoke.py が使用）。
2. 手元でのパイプライン素振り:
       python -m lipreading.synthetic --output data/synthetic
       python -m lipreading.train --data data/synthetic
       python -m lipreading.eval  --model runs/best.pt --data data/synthetic

【設計】クラス間の分離は意図的に大きくしてある（周波数 1〜、振幅・横伸びも段階差）。
「簡単すぎる」のは仕様 — 合成データで学習が収束しないならコードのバグと断定できる
ようにするための設計であり、難しくして精度がデータ起因で揺れると配線確認に使えない。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .landmarks import FEATURE_VERSION, NUM_LIP_POINTS, flatten_feature


def synthetic_sequence(class_id: int, rng: np.random.Generator, num_frames: int = 40) -> np.ndarray:
    """1 クリップ分の合成系列 (num_frames, FEATURE_DIM) を生成する。

    唇 40 点を楕円周上に置き、縦半径（口の開き）を class_id 依存の周波数・振幅で
    正弦波振動させる。座標のスケール（±0.1〜0.3 程度）は normalize_lip_points の
    出力（両目間距離=1 の座標系）に合わせてあり、実データと同じ数値レンジで
    モデルに入る。
    """
    # 楕円周上の 40 点。実際の LIP_LANDMARKS の並び（外輪郭 20 + 内輪郭 20）とは
    # 幾何が違うが、モデルは点の意味を仮定しない（ただの 80 次元系列）ので問題ない。
    angles = np.linspace(0.0, 2.0 * np.pi, num=NUM_LIP_POINTS, endpoint=False)

    # クラス毎の弁別特徴（意図的に大きく分離。モジュールdocstring参照）:
    freq = 1.0 + class_id            # 開閉の速さ: 1, 2, 3, ... 回/クリップ
    amp = 0.05 + 0.02 * class_id     # 開閉の深さ
    rx = 0.15 + 0.03 * class_id      # 口の横幅
    phase = rng.uniform(0.0, 2.0 * np.pi)  # クリップ毎の位相ズレ（開始タイミングのブレ）

    frames = []
    for t in range(num_frames):
        # 口の開き ry(t): 0（閉じ）〜 amp（全開）を周波数 freq で往復。
        ry = amp * (0.5 + 0.5 * np.sin(2.0 * np.pi * freq * t / num_frames + phase))
        pts = np.stack([rx * np.cos(angles), ry * np.sin(angles)], axis=1)
        # 検出ゆらぎを模した微小ノイズ（クラス分離を壊さない大きさに抑える）。
        pts += rng.normal(0.0, 0.003, size=pts.shape)
        frames.append(flatten_feature(pts.astype(np.float32)))
    return np.stack(frames).astype(np.float32)


def write_synthetic_dataset(root: Path, num_classes: int = 4, clips_per_class: int = 24,
                            num_frames: int = 40, seed: int = 0) -> dict[str, int]:
    """extract.py の出力互換レイアウトで合成データセットを書き出す。

    クリップ長は num_frames±25% でばらつかせ、dataset 側の固定長リサンプルの
    経路（超過サンプリング・不足対応の両方）が実際に踏まれるようにする。
    返り値は labels.json と同じ word → index の対応。
    """
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    label_map = {f"word{i:02d}": i for i in range(num_classes)}
    (root / "labels.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for word, cls in label_map.items():
        out_dir = root / word
        out_dir.mkdir(parents=True, exist_ok=True)
        for j in range(clips_per_class):
            t = int(rng.integers(int(num_frames * 0.75), int(num_frames * 1.25) + 1))
            feat = synthetic_sequence(cls, rng, num_frames=t)
            # version は extract.py と同じ規約で埋める（dataset が照合する）。
            np.savez_compressed(out_dir / f"clip_{j:03d}.npz", feat=feat, version=FEATURE_VERSION)
    return label_map


def main() -> None:
    ap = argparse.ArgumentParser(description="パイプライン検証用の合成データ生成（実性能の指標にはならない）")
    ap.add_argument("--output", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--clips", type=int, default=24, help="1 クラスあたりのクリップ数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    label_map = write_synthetic_dataset(args.output, num_classes=args.classes,
                                        clips_per_class=args.clips, seed=args.seed)
    print(f"完了: {args.classes} クラス × {args.clips} クリップ -> {args.output}")
    print(f"labels: {label_map}")


if __name__ == "__main__":
    main()
