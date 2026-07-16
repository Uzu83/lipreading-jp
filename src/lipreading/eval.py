"""学習済みモデルの評価: overall / per-class accuracy と混同行列。

例:
    python -m lipreading.eval --model runs/best.pt --data data/processed

ロードマップ「母音 5 種の分類で精度検証」の受け皿。どの語がどの語に化けるかを
混同行列で見て、撮り直し・語彙の入れ替え・拡張強度の調整に繋げる。

【注意】--data に学習時と同じディレクトリを渡すと、学習時の val を含む「見たデータ」
への評価になる（= テストではない）。train 側は既にセッション単位 leave-session-out に
対応済み（splits.resolve_split）だが、それは学習内の train/val 分割であって eval とは別。
eval に渡すデータは依然として撮影セッションを分けた未見データが望ましい。将来的には
train/val/test 3 分割 or セッション単位 CV に移行する（splits.py のコメント参照）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import LipDataset
from .landmarks import FEATURE_VERSION
from .model import LipWordClassifier


def load_checkpoint(model_path: Path):
    """checkpoint を読み、特徴バージョンを照合してモデルを復元する。

    infer.py と共通のロード経路。バージョン照合をロード時に必ず通すため、
    torch.load を直接呼ばずこの関数を使うこと。
    """
    ckpt = torch.load(model_path, map_location="cpu")
    # v1 時代の checkpoint には feature_version が無い → 1 とみなす。
    ckpt_version = int(ckpt.get("feature_version", 1))
    if ckpt_version != FEATURE_VERSION:
        raise SystemExit(
            f"特徴バージョン不一致: checkpoint は v{ckpt_version}、コードは v{FEATURE_VERSION}。"
            f" このモデルは旧特徴で学習されています。再抽出 + 再学習してください"
            f"（経緯は landmarks.py のバージョン履歴コメント参照）。"
        )
    label_map: dict[str, int] = ckpt["label_map"]
    # hidden を checkpoint から復元する。デフォルト決め打ちだと、hidden を変えて
    # 学習したモデルが state_dict の shape 不一致で再ロード不能になる
    # （合成データの学習スモークテストが実際に踏んだバグ。2026-07-15）。
    model = LipWordClassifier(num_classes=len(label_map), hidden=int(ckpt.get("hidden", 128)))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, label_map, int(ckpt.get("seq_len", 32))


@torch.no_grad()
def evaluate(model, loader, num_classes: int) -> tuple[float, np.ndarray]:
    """overall accuracy と混同行列 (真値 × 予測) を返す。"""
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for feats, labels in loader:
        preds = model(feats).argmax(1)
        for t, p in zip(labels.tolist(), preds.tolist()):
            confusion[t, p] += 1
    total = int(confusion.sum())
    acc = float(np.trace(confusion)) / total if total else 0.0
    return acc, confusion


def print_report(confusion: np.ndarray, id_to_word: dict[int, str]) -> None:
    """per-class 表と混同行列をラベル ID 順で表示する（順序を固定して diff 可能にする）。"""
    print("\n== per-class ==")
    print(f"{'word':<12} {'support':>7} {'correct':>7} {'acc':>6}")
    for i in range(confusion.shape[0]):
        support = int(confusion[i].sum())
        correct = int(confusion[i, i])
        # support 0 を 0.0 と表示すると「全滅した」ように読めるため N/A と区別する。
        acc = f"{correct / support:.3f}" if support else "  N/A"
        print(f"{id_to_word[i]:<12} {support:>7} {correct:>7} {acc:>6}")

    print("\n== confusion matrix (行=真値, 列=予測) ==")
    # 語が多いと横に伸びるため 6 文字に切り詰めて表示（完全なラベルは per-class 表を参照）。
    heads = [id_to_word[i][:6] for i in range(confusion.shape[0])]
    print(" " * 8 + " ".join(f"{h:>6}" for h in heads))
    for i, row in enumerate(confusion):
        print(f"{heads[i]:>8}" + " ".join(f"{v:>6d}" for v in row))


def main() -> None:
    ap = argparse.ArgumentParser(description="口唇単語分類の評価（per-class 精度 + 混同行列）")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    model, label_map, seq_len = load_checkpoint(args.model)
    # 評価に拡張を掛けてはいけないため augment は常に False（LipDataset の既定値だが明示する）。
    ds = LipDataset(args.data, seq_len=seq_len, augment=False)
    if ds.label_map != label_map:
        # ID の意味がズレたまま評価すると混同行列が全部デタラメになるため即死させる。
        raise SystemExit(
            f"label_map 不一致: checkpoint={label_map} / data={ds.label_map}。"
            f" 学習時と同じ語彙構成のデータを渡してください。"
        )

    acc, confusion = evaluate(model, DataLoader(ds, batch_size=args.batch_size), ds.num_classes)
    print(f"data={args.data}  samples={len(ds)}  classes={ds.num_classes}")
    print(f"overall accuracy = {acc:.3f}")
    print_report(confusion, {v: k for k, v in label_map.items()})


if __name__ == "__main__":
    main()
