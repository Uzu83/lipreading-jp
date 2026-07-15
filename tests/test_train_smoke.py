"""合成データでの学習スモークテスト（torch が必要。CI の通常ジョブでは skip）。

**これは配線確認であり実性能の保証ではない**（合成データは意図的に簡単にしてある。
synthetic.py 参照）。確認するのは「dataset → 層化分割 → augment → model → train loop →
checkpoint 保存 → 再ロード」の全段が壊れていないこと。

実行方法:
- ローカル: torch 入りの venv で `pytest tests -q`（このテストも走る）
- CI: 通常ジョブは torch を入れないため自動 skip。手動起動の smoke ジョブ
  （workflow_dispatch）でのみ実行される。常時 skip のテストは腐るので、
  実装を変えたらローカルで必ず一度回すこと。

【フレーキー対策（2026-07-15 異モデルレビューの指摘を採用）】
- seed 全固定（numpy / torch）。データ生成も seed 固定。
- 判定は「チャンスレート超え」ではなく固定閾値（偶然で超えることがあるため）。
- クラス間分離を大きくした合成データ + 十分な epoch 数で、閾値 0.8 に対して
  実際は 1.0 近くまで出る余裕を持たせている。
"""

import numpy as np
import pytest

# import は torch の存在確認の後でないと CI（torch 無し）で collection エラーになる。
torch = pytest.importorskip("torch")

from lipreading.eval import evaluate, load_checkpoint  # noqa: E402
from lipreading.landmarks import FEATURE_VERSION  # noqa: E402
from lipreading.model import LipWordClassifier  # noqa: E402
from lipreading.synthetic import write_synthetic_dataset  # noqa: E402
from lipreading.train import build_loaders, run_epoch  # noqa: E402


def test_train_pipeline_end_to_end(tmp_path):
    np.random.seed(0)
    torch.manual_seed(0)

    data_dir = tmp_path / "synthetic"
    write_synthetic_dataset(data_dir, num_classes=4, clips_per_class=24, seed=0)

    cfg = {"seq_len": 32, "batch_size": 16, "lr": 1e-3, "val_split": 0.2,
           "seed": 42, "augment": True}
    train_loader, val_loader, ds = build_loaders(data_dir, cfg)
    assert ds.num_classes == 4
    # 層化分割: 4 クラス × 24 本 × 0.2 = val 20 本、train 76 本。
    assert len(val_loader.dataset) == 20
    assert len(train_loader.dataset) == 76

    model = LipWordClassifier(num_classes=4, hidden=32)  # スモーク用に小さく（速度優先）
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    import copy

    best_acc, best_state = 0.0, None
    for _ in range(20):
        run_epoch(model, train_loader, criterion, optimizer, "cpu")
        _, va_acc = run_epoch(model, val_loader, criterion, None, "cpu")
        if va_acc >= best_acc:
            # 最終 epoch ではなく「ベスト時点」の重みを保存する（train.py と同じ動き）。
            # 最終 epoch を保存すると、一度 0.8 を超えた後に悪化した場合に
            # 再ロード後の assert だけが落ちるフレーキーの温床になる。
            best_acc, best_state = va_acc, copy.deepcopy(model.state_dict())
        if best_acc >= 0.9:  # 早期終了（十分学習できたと確認できたら回し続けない）
            break

    # 固定閾値 0.8（4 クラスのチャンスレートは 0.25。合成データは意図的に簡単なので
    # ここに届かないのはデータではなくコードの破壊を意味する）。
    assert best_acc >= 0.8, f"合成データで学習が収束しない: best_val_acc={best_acc}"

    # checkpoint の保存 → 再ロード → 評価の経路も通す（eval.py / infer.py が使う経路）。
    # hidden の保存漏れは実際にここで shape 不一致として検出された（eval.load_checkpoint 参照）。
    ckpt_path = tmp_path / "best.pt"
    torch.save({"model": best_state, "label_map": ds.label_map,
                "seq_len": cfg["seq_len"], "feature_version": FEATURE_VERSION,
                "hidden": 32}, ckpt_path)
    model2, label_map, seq_len = load_checkpoint(ckpt_path)
    assert label_map == ds.label_map
    acc, confusion = evaluate(model2, val_loader, num_classes=4)
    assert confusion.sum() == 20
    assert acc >= 0.8


def test_old_feature_version_checkpoint_is_rejected(tmp_path):
    # v1 checkpoint（feature_version キー無し）は明確なエラーで弾かれること。
    model = LipWordClassifier(num_classes=2, hidden=16)
    ckpt_path = tmp_path / "old.pt"
    torch.save({"model": model.state_dict(), "label_map": {"a": 0, "b": 1},
                "seq_len": 32}, ckpt_path)
    with pytest.raises(SystemExit, match="特徴バージョン不一致"):
        load_checkpoint(ckpt_path)


def test_old_feature_version_npz_is_rejected(tmp_path):
    # v1 npz（version キー無し）を含むデータは Dataset 構築時に即死すること。
    from lipreading.dataset import LipDataset
    from lipreading.landmarks import FEATURE_DIM

    (tmp_path / "labels.json").write_text('{"a": 0}', encoding="utf-8")
    (tmp_path / "a").mkdir()
    np.savez_compressed(tmp_path / "a" / "old.npz",
                        feat=np.zeros((10, FEATURE_DIM), dtype=np.float32))
    with pytest.raises(ValueError, match="特徴バージョン不一致"):
        LipDataset(tmp_path)


def test_malformed_npz_is_rejected(tmp_path):
    # version が正しくても形状不正・NaN 混入は起動時に弾くこと
    # （すり抜けると後段の謎クラッシュ or NaN 学習として静かに壊れる）。
    from lipreading.dataset import LipDataset
    from lipreading.landmarks import FEATURE_DIM

    (tmp_path / "labels.json").write_text('{"a": 0}', encoding="utf-8")
    (tmp_path / "a").mkdir()
    bad = tmp_path / "a" / "bad.npz"

    np.savez_compressed(bad, feat=np.zeros((10, 7), dtype=np.float32), version=FEATURE_VERSION)
    with pytest.raises(ValueError, match="形状が不正"):
        LipDataset(tmp_path)

    feat = np.zeros((10, FEATURE_DIM), dtype=np.float32)
    feat[3, 5] = np.nan
    np.savez_compressed(bad, feat=feat, version=FEATURE_VERSION)
    with pytest.raises(ValueError, match="NaN"):
        LipDataset(tmp_path)


def test_all_singleton_classes_abort_instead_of_empty_val(tmp_path):
    # 全クラス 1 クリップだと層化分割は val を空にする。黙って進めると
    # 「一度も検証していないモデル」が best.pt になるため明示的に停止すること。
    data_dir = tmp_path / "syn"
    write_synthetic_dataset(data_dir, num_classes=3, clips_per_class=1, seed=0)
    cfg = {"seq_len": 32, "batch_size": 16, "lr": 1e-3, "val_split": 0.2,
           "seed": 42, "augment": False}
    with pytest.raises(SystemExit, match="検証データ"):
        build_loaders(data_dir, cfg)
