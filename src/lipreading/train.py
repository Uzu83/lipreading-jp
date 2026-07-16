"""単語分類モデルの学習スクリプト。

例:
    python -m lipreading.train --data data/processed --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .dataset import LipDataset
from .landmarks import FEATURE_VERSION
from .model import LipWordClassifier
from .splits import resolve_split, session_of


def load_config(path: Path | None) -> dict:
    cfg = {
        "seq_len": 32, "batch_size": 16, "epochs": 40, "lr": 1e-3, "val_split": 0.2,
        "seed": 42, "augment": True, "hidden": 128, "split": "auto",
    }
    if path and path.exists():
        import yaml  # 遅延 import

        cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return cfg


def run_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    for feats, labels in loader:
        feats, labels = feats.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(feats)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * feats.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += feats.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def build_loaders(data_dir: Path, cfg: dict) -> tuple[DataLoader, DataLoader, LipDataset]:
    """層化分割で train/val の DataLoader を作る（テストからも呼べるよう関数化）。

    データ拡張は学習側にしか掛けてはいけないため、同じディレクトリから
    augment だけ違う **2 つの Dataset インスタンス**を作り、それぞれを層化分割の
    インデックスで Subset する。1 インスタンスを共有すると val にも拡張が掛かり、
    検証精度が実性能とズレる（静かに壊れて気づけない類のバグ）。
    """
    ds_train_full = LipDataset(data_dir, seq_len=cfg["seq_len"],
                               augment=cfg["augment"], aug_seed=cfg["seed"])
    ds_val_full = LipDataset(data_dir, seq_len=cfg["seq_len"], augment=False)
    if len(ds_train_full) == 0:
        raise SystemExit("学習データが空です。先に extract.py で特徴を作ってください。")
    if ds_train_full.num_classes < 2:
        raise SystemExit("クラスが 2 未満です。data/<word>/ を 2 語以上用意してください。")

    # 分割の意思決定は splits.resolve_split に一任する（判定ロジックを train.py に置かない。
    # torch を引く train.py は通常 CI でテストできないため。splits.py 参照）。
    # ファイル名 <語>_<session>_<連番> から session を復元し、セッション単位 leave-session-out
    # と層化フォールバックを自動選択する（split: auto / session / clip）。
    labels = [label for _, label in ds_train_full.samples]
    sessions = [session_of(path.stem) for path, _ in ds_train_full.samples]
    mode = cfg.get("split", "auto")  # cfg.get 必須: split キー無しの dict を渡すテストがある。
    try:
        split = resolve_split(labels, sessions, mode, cfg["val_split"], seed=cfg["seed"])
    except ValueError as e:
        raise SystemExit(str(e))  # 引数不正・分割不能は即死（メッセージはそのまま）。
    for w in split.warnings:
        print(f"[warn] {w}")
    print(f"split: method={split.method}  val_sessions={split.val_sessions}  "
          f"train={split.train_idx.size}  val={split.val_idx.size}")
    train_idx, val_idx = split.train_idx, split.val_idx
    if val_idx.size == 0:
        # 全クラスが 1 件だと層化分割は val を空にする（1 件クラスは train 優先の仕様）。
        # 黙って進めると val acc が常に 0.0 → best_acc(初期値0.0) との >= 比較が毎 epoch
        # 成立し、「一度も検証していないモデル」が best.pt として正常保存されてしまう。
        raise SystemExit("検証データを確保できません。各語に最低 2 クリップ用意してください。")

    # drop_last の条件: BatchNorm1d は学習モードでバッチ 1 件だと分散が計算できず
    # クラッシュする（"Expected more than 1 value per channel"）。端数バッチが 1 件に
    # なる場合だけ切り捨てる。データが少なく全体が 1 バッチしかないときは切り捨てない
    # （学習データが空になる方が致命的）。val は eval モード（running stats 使用）なので不要。
    drop_last = (len(train_idx) % cfg["batch_size"] == 1) and (len(train_idx) > cfg["batch_size"])

    train_loader = DataLoader(Subset(ds_train_full, train_idx.tolist()),
                              batch_size=cfg["batch_size"], shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(Subset(ds_val_full, val_idx.tolist()), batch_size=cfg["batch_size"])
    return train_loader, val_loader, ds_train_full


def main() -> None:
    ap = argparse.ArgumentParser(description="口唇単語分類の学習")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  config={cfg}")

    train_loader, val_loader, ds = build_loaders(args.data, cfg)
    print(f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  "
          f"classes={ds.num_classes}  (特徴 v{FEATURE_VERSION})")

    model = LipWordClassifier(ds.num_classes, hidden=cfg["hidden"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    args.out.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device)
        print(f"[{epoch:3d}] train loss={tr_loss:.3f} acc={tr_acc:.3f} | val loss={va_loss:.3f} acc={va_acc:.3f}")
        if va_acc >= best_acc:
            best_acc = va_acc
            # feature_version を必ず埋める（infer/eval が照合する。landmarks.py の不変条件）。
            # hidden も必須 — 無いと再ロード時に shape 不一致になる（eval.load_checkpoint 参照）。
            torch.save(
                {"model": model.state_dict(), "label_map": ds.label_map,
                 "seq_len": cfg["seq_len"], "feature_version": FEATURE_VERSION,
                 "hidden": cfg["hidden"]},
                args.out / "best.pt",
            )
    (args.out / "metrics.json").write_text(json.dumps({"best_val_acc": best_acc}, indent=2))
    print(f"完了: best_val_acc={best_acc:.3f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
