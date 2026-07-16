"""データファイル走査の共通経路（純 stdlib。単体テスト対象）。

【この関数が存在する理由（地雷の記録）】`pathlib.Path.glob("*.mp4")` は
`glob.glob` と**違い**、先頭 "." の隠しファイルにもマッチする（2026-07-16 の
異モデルレビューで発覚。当初「pathlib の glob は dotfile を拾わない」という
誤った前提で録画の一時ファイルを .rec_ 隠し名にしていた）。素の glob を使うと:

- record.py がクラッシュ時に残した録画途中の `.rec_*.mp4` を採用済みと数える
- extract.py が未完成の動画を特徴抽出してしまう
- dataset.py が macOS の AppleDouble（`._*.npz`、外付けドライブで自動生成）を
  np.load してクラッシュする

データセットに触れる glob は必ずこの visible_glob を通すこと。
"""

from __future__ import annotations

from pathlib import Path


def visible_glob(root: Path, pattern: str) -> list[Path]:
    """root.glob(pattern) から隠しファイル（"." 始まり）を除いたソート済みリスト。"""
    if not root.exists():
        return []
    return sorted(p for p in root.glob(pattern) if not p.name.startswith("."))
