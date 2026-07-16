# lipreading-jp

**日本語の読唇（リップリーディング）を、単語レベルから始める OSS プロジェクト。**

口元の動きだけから発話内容を推定します。まずは「あ・い・う・え・お」や日常語 50〜100 語の**単語分類**を MVP とし、文レベルは次フェーズに置きます。

> ⚠️ **現状はスキャフォールド（土台）です。** データ抽出パイプライン・学習/推論スクリプト・データセット定義は揃っていますが、学習済みモデルはまだ同梱していません。まず自分で数百〜数千クリップを撮影し、学習する流れです。GPU（Colab 可）を推奨します。

## なぜ単語レベルからか

日本語読唇をゼロから文レベルで学習させるには、大量の映像データがボトルネックになります。土日〜短期間で「動くもの」に到達するため、次の割り切りを採用します。

- **スコープ限定**：単語（母音 5 種＋日常語）から。文は次フェーズ。
- **軽量な特徴**：フレームごとに MediaPipe FaceMesh で口周辺のランドマーク／ROI を抽出し、映像そのものではなく低次元の系列を学習に使う。
- **転移学習**：フルスクラッチではなく、口形の系列から単語を当てる軽量モデル（3D-CNN + GRU）で少数データに適応。将来は Auto-AVSR 等の事前学習特徴の利用を検討。

## パイプライン全体

```
撮影(mp4) ──► extract.py ──► ランドマーク系列(.npz) ──► train.py ──► model.pt
   │            (MediaPipe)      (口ROI/landmarks)      (1D-CNN+BiGRU)
   └─ label(単語)                                    ──► eval.py（per-class精度+混同行列）
                                                     ──► infer.py（Webカメラ/動画で推論）
```

## セットアップ

**Python 3.10 以上が必要**（macOS 標準の `python3` は 3.9 のことがあり、その場合そのままでは入りません）。

```bash
# uv がある場合（推奨。Python 3.12 も自動で用意される）
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,record]"

# 標準ツールの場合（python3 が 3.10+ であること。`python` ではなく `python3`）
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,record]"
```

- `[record]` は撮影ヘルパーの日本語オーバーレイ用（Pillow）。学習・推論だけなら `[dev]` のみで可。
- 注意: **uv で作った venv には pip が入っていない**。その venv では `pip ...` ではなく `uv pip ...` を使うこと。
- 以降のコマンド例の `python` は「venv を activate した状態」を前提とする（venv 内には `python` が生える）。

## 使い方

### 1. 単語リストを決める
`configs/words_ja.txt`（母音＋日常語）。1 行 1 語。

### 2. クリップを撮る
```bash
python -m lipreading.record --session s01 --clips 30   # 撮影ヘルパー（採番・保存先を自動化）
```
`data/raw/<word>/*.mp4` に単語ごとの短いクリップが溜まる（手動配置も可。撮影ガイドは [`docs/recording.md`](docs/recording.md)）。

### 3. 特徴を抽出
```bash
python -m lipreading.extract --input data/raw --output data/processed
```

### 4. 学習
```bash
python -m lipreading.train --data data/processed --config configs/base.yaml
```

### 5. 評価（per-class 精度 + 混同行列）
```bash
python -m lipreading.eval --model runs/best.pt --data data/processed
```
どの語がどの語に化けているかを混同行列で見て、撮り直し・語彙の入れ替えに繋げる。
※学習と同じディレクトリを渡すと「見たデータ」への評価になる点に注意（撮影セッションを分けた未見データ推奨）。

### 6. 推論（Web カメラ or 動画）
```bash
python -m lipreading.infer --model runs/best.pt --source 0        # Webカメラ
python -m lipreading.infer --model runs/best.pt --source clip.mp4 # 動画
```

## 撮影前にパイプラインを素振りする（合成データ）

実映像なしで extract 以外の全段（dataset → train → eval）を確認できる。
**配線確認用であり実性能の指標にはならない。**

```bash
python -m lipreading.synthetic --output data/synthetic
python -m lipreading.train --data data/synthetic
python -m lipreading.eval  --model runs/best.pt --data data/synthetic
```

開発者向け: torch 入りの venv で `pytest tests -q` を回すと、上記に相当する
学習スモークテスト（`tests/test_train_smoke.py`）も実行される（CI の通常ジョブは
torch を入れないため自動 skip。手動起動の smoke ジョブで実行可）。

## 設計メモ

- **口 ROI 抽出**：FaceMesh の唇ランドマーク（内輪郭・外輪郭）から正規化した (x, y) 系列を作り、話者の顔サイズ・位置・**傾き（ロール回転）**に不変な特徴にする（ピクセル座標に戻してから正規化。詳細と特徴バージョンの履歴は `landmarks.py` のコメント参照）。
- **特徴バージョン**：特徴定義を変えたら `FEATURE_VERSION` を上げる。`.npz` と checkpoint に埋め込まれ、不一致は読み込み時にエラーになる（旧特徴と新モデルの混在事故を防ぐ）。
- **系列長**：各クリップを固定長 `T` にリサンプル（不足はパディング、超過は等間隔サンプリング）。
- **データ拡張**：学習時のみ、時間相関ノイズ・異方性スケール・時間トリム（`augment.py`）。少数データの過学習対策。
- **train/val 分割**：クリップ単位層化分割 + セッション単位 leave-session-out（自動。`splits.py`）。少数データで val からクラスが欠けるのを層化分割で防ぎつつ、複数セッションあればセッションを丸ごと val に回して精度の過大評価を防ぐ（`split: auto`）。
- **モデル**：ランドマーク系列 → 時間方向の 1D 畳み込み＋双方向 GRU → 単語分類（CE 損失）。データが増えたら CTC で文レベルへ拡張。
- **文脈補完のアイデア**：大阪大学 Lip2ja の「口形コード＋LLM」の発想に倣い、視覚特徴の候補列を LLM で日本語として尤もらしく補正する後段は将来の拡張候補。

## ロードマップ

- [x] データ抽出パイプライン（MediaPipe）
- [x] 学習・推論スクリプトの骨組み
- [x] 回転正規化・特徴バージョン管理・層化分割・データ拡張・評価スクリプト
- [x] 合成データによる end-to-end 配線検証（実データなしで学習ループを確認）
- [ ] 母音 5 種の分類で精度検証（要・実撮影データ）
- [ ] 日常語 50〜100 語へ拡張
- [ ] 事前学習特徴（Auto-AVSR 等）の転移
- [ ] 文レベル（CTC）＋ LLM 文脈補完

## 参考

- LipNet（STCNN + CTC）／ LipNet-JP（JPHACKS）
- Auto-AVSR ／ Visual Speech Recognition for Multiple Languages
- Lip2ja（口形コード + LLM）

## ライセンス

MIT
