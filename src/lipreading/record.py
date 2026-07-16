"""Web カメラ撮影ヘルパー。データ収集（1 語 30〜100 クリップ × 22 語）の摩擦を下げる。

例:
    pip install -e ".[record]"   # 日本語オーバーレイ用に Pillow を入れる（無くても動く）
    python -m lipreading.record --session s01 --clips 30
    python -m lipreading.record --session s02 --only あ,い,う,え,お   # 母音だけ再撮影

1 語ずつプレビューを表示し、SPACE → 3-2-1 カウントダウン → --duration 秒録画 →
`data/raw/<語>/<語>_<session>_<NNN>.mp4` に保存する（docs/recording.md の命名規約）。

キー操作:
    SPACE = 録画開始 / r = 直前のクリップを不採用にする / n = 次の語へ / q = 終了

【設計上の決めごと（WHY を残す）】
- **--clips は「語あたりの合計目標本数」**。既存 12 本で --clips 30 なら残り 18 本だけ
  撮る（毎回 30 本撮り直しになる誤解を防ぐ。ゲート1レビューで確定した仕様）。
- **不採用クリップは削除せず `<語>/_rejected/` へ移動**する。撮影済み映像の削除は
  取り返しがつかないので行わない。`_rejected` は extract の対象外（word ディレクトリの
  直下しか glob しないため構造的に見えない）。
- **番号は再利用しない**。採番は採用済み + _rejected の両方を見て max+1 を返す。
  reject した番号を使い回すと「後から _rejected を復活させたら衝突」が起きる。
- **録画中の一時ファイルは `.rec_` プレフィクス（隠しファイル）**に書き、録画の
  健全性検証（下記）を通ってから正式名へ rename する。注意: pathlib.Path.glob は
  dotfile にもマッチするため「隠しだから拾われない」は**成立しない**。走査側は
  必ず fsutil.visible_glob で除外する（当初この前提を誤っていた。fsutil.py 参照）。
  拡張子は .mp4 のまま（VideoWriter は拡張子でコンテナを決めるため .part 等は不可）。
- **rename（採用確定）の前に録画の健全性を検証する**: VideoWriter が開けたか、
  最低フレーム数を書けたか、書いた mp4 を再オープンして 1 フレーム読めるか。
  検証に落ちたクリップは .rec_ のまま残して採用しない（壊れた mp4 が「撮れた
  つもり」でデータセットに混入するのが最悪の事故のため）。
- **保存フレームは非反転**。プレビューだけ鏡像（flip）にする。保存まで反転すると
  推論側（infer.py は非反転）と特徴の左右が食い違い、分布ズレの原因になる。
- **オーバーレイは表示用コピーにだけ描く**。録画フレームに文字が焼き込まれると
  口 ROI と無関係な画素が混ざり、将来 ROI 抽出方式を変えた時の地雷になる。
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from .fsutil import visible_glob

# 不採用クリップの退避先（各語ディレクトリの直下）。先頭 "_" は extract.py の
# トップレベル走査からも除外される規約（extract.py 参照）。
REJECTED_DIR = "_rejected"

# 日本語が描けるフォントの探索候補（上から順に試す）。同梱はしない
# （ライセンスと容量の問題。ゲート1レビューで確定）。見つからなければ
# cv2.putText（CJK は "?" になる）+ ターミナル表示にフォールバックする。
_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    # Linux（ディストリでパスが揺れる）
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    # Windows
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
]


# ---------------------------------------------------------------------------
# 純ロジック（cv2 非依存。CI の単体テスト対象）
# ---------------------------------------------------------------------------


def load_words(path: str | Path) -> list[str]:
    """単語リストを読む（# コメント・空行はスキップ、前後空白除去、重複は先勝ち）。"""
    words: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if not w or w.startswith("#"):
            continue
        if w not in words:
            words.append(w)
    return words


def clip_filename(word: str, session: str, index: int) -> str:
    """命名規約 `<語>_<session>_<NNN>.mp4`（docs/recording.md）。"""
    return f"{word}_{session}_{index:03d}.mp4"


def next_clip_index(existing_names, word: str, session: str) -> int:
    """次の連番を返す（max+1。欠番は埋めない = 不採用番号を再利用しない）。

    existing_names には採用済みと _rejected の**両方**のファイル名を渡すこと。
    正規表現は語の完全一致を要求する（「あ」のパターンが「ありがとう_...」に
    誤マッチしない — 語直後に "_" を要求するため）。
    """
    pat = re.compile(rf"^{re.escape(word)}_{re.escape(session)}_(\d+)\.mp4$")
    nums = [int(m.group(1)) for name in existing_names if (m := pat.match(name))]
    return max(nums, default=0) + 1


def naming_error(words: list[str], session: str) -> str | None:
    """語・session が命名規約と両立するか検査する（NG なら理由を返す）。

    ファイル名を `_` 区切りでパースするため、語・session に `_` が入ると
    採番の正規表現が壊れる。撮影を始める前に弾く。
    """
    if not session or "_" in session or "/" in session:
        return f"session 名が不正です: {session!r}（英数字推奨。'_' と '/' は不可）"
    for w in words:
        if "_" in w or "/" in w:
            return f"語に '_' や '/' は使えません: {w!r}（ファイル名規約と衝突する）"
    return None


def select_words(words: list[str], only: str | None) -> list[str]:
    """--only のカンマ区切り指定で語を絞る（words ファイルの順序を保つ）。

    リストに無い語を黙って無視すると「撮ったつもりで 1 語丸ごと欠ける」ため、
    未知の語は明示的にエラーにする。
    """
    if not only:
        return words
    wanted = [w.strip() for w in only.split(",") if w.strip()]
    unknown = [w for w in wanted if w not in words]
    if unknown:
        raise ValueError(f"--only に words ファイルに無い語があります: {unknown}")
    return [w for w in words if w in wanted]


# ---------------------------------------------------------------------------
# ここから下は Web カメラ必須の UI 層（薄く保つ。単体テスト対象外）
# ---------------------------------------------------------------------------


def _accepted_count(word_dir: Path) -> int:
    """採用済みクリップ数（全 session 合算 = --clips の判定対象）。

    visible_glob 必須: 素の glob だとクラッシュ残骸の .rec_*.mp4 を採用済みと
    数えて目標到達を誤判定する（fsutil.py 参照）。
    """
    return len(visible_glob(word_dir, "*.mp4"))


def _known_names(word_dir: Path) -> list[str]:
    """採番用: 採用済み + _rejected のファイル名（番号再利用防止のため両方見る）。"""
    names = [p.name for p in visible_glob(word_dir, "*.mp4")]
    names += [p.name for p in visible_glob(word_dir / REJECTED_DIR, "*.mp4")]
    return names


def _load_font(explicit: str | None, size: int = 40):
    """Pillow の CJK フォントを解決する。無ければ None（ASCII フォールバック）。"""
    try:
        from PIL import ImageFont
    except ImportError:
        print("[info] Pillow 未導入のため映像内の日本語表示は無効です"
              "（`pip install -e '.[record]'` で有効化。語はターミナルに表示されます）")
        return None
    candidates = ([explicit] if explicit else []) + _FONT_CANDIDATES
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(str(path), size=size)
    print("[info] 日本語フォントが見つかりません（--font で指定可）。ターミナル表示で代替します")
    return None


def _draw_overlay(frame, lines: list[str], font):
    """表示用コピーにテキストを重ねて返す（録画フレームには絶対に描かない）。"""
    import cv2
    import numpy as np

    disp = frame.copy()
    if font is not None:
        from PIL import Image, ImageDraw

        img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for i, line in enumerate(lines):
            # 黒縁取り + 白文字（背景の明暗によらず読めるように）
            draw.text((21, 21 + i * 52), line, font=font, fill=(0, 0, 0))
            draw.text((20, 20 + i * 52), line, font=font, fill=(255, 255, 255))
        disp = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    else:
        for i, line in enumerate(lines):
            cv2.putText(disp, line, (20, 50 + i * 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return disp


def _show(window: str, frame) -> int:
    import cv2

    cv2.imshow(window, frame)
    return cv2.waitKey(1) & 0xFF


# 採用に必要な最小フレーム数。これ未満のクリップは発話が写っていないとみなす
# （5 フレーム未満を seq_len=32 に引き伸ばしても学習ノイズにしかならない）。
_MIN_CLIP_FRAMES = 5


def _clip_is_valid(path: Path, frames_written: int) -> bool:
    """録画済み一時ファイルの健全性検証（rename して採用する前に必ず通す）。

    フレーム数・ファイルサイズに加えて「再オープンして 1 フレーム読めるか」まで
    確認する。コーデック/コンテナの問題で「サイズはあるが再生不能な mp4」が
    できることがあるため（ゲート2レビューの指摘を採用）。
    """
    import cv2

    if frames_written < _MIN_CLIP_FRAMES:
        return False
    if not path.exists() or path.stat().st_size < 1024:  # ヘッダのみ等の壊れファイル
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read()
    finally:
        cap.release()
    return bool(ok)


def _record_word(cap, word: str, word_dir: Path, session: str, target_total: int,
                 duration: float, fps: float, font, window: str) -> str:
    """1 語分の撮影ループ。返り値は "next"（次の語へ）か "quit"。"""
    import cv2

    word_dir.mkdir(parents=True, exist_ok=True)
    last_saved: Path | None = None

    while True:
        n = _accepted_count(word_dir)
        if n >= target_total:
            print(f"[done] {word}: {n}/{target_total} 本（目標到達）")
            return "next"
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("カメラからフレームを取得できません。")
        # プレビューのみ鏡像（構え直しやすい）。保存は非反転（モジュール docstring 参照）。
        disp = _draw_overlay(cv2.flip(frame, 1),
                             [f"{word}", f"{n}/{target_total}  [SPACE]録画 [r]撮り直し [n]次 [q]終了"],
                             font)
        key = _show(window, disp)
        if key == ord("q"):
            return "quit"
        if key == ord("n"):
            return "next"
        if key == ord("r") and last_saved is not None and last_saved.exists():
            rej = word_dir / REJECTED_DIR
            rej.mkdir(exist_ok=True)
            last_saved.rename(rej / last_saved.name)  # 削除はしない（docstring 参照）
            print(f"[reject] {last_saved.name} -> {REJECTED_DIR}/")
            last_saved = None
            continue
        if key != ord(" "):
            continue

        # ---- カウントダウン（この間もプレビューは動かし続ける） ----
        for count in (3, 2, 1):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.7:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("カメラからフレームを取得できません。")
                _show(window, _draw_overlay(cv2.flip(frame, 1), [f"{word}", str(count)], font))

        # ---- 録画（隠し一時ファイルに書き、健全性検証を通ったら正式名へ rename） ----
        index = next_clip_index(_known_names(word_dir), word, session)
        final_path = word_dir / clip_filename(word, session, index)
        tmp_path = word_dir / f".rec_{final_path.name}"
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise SystemExit("VideoWriter を開けません（mp4v コーデックが使えない環境の可能性）。")
        # 終了判定はフレーム数でなく実時間（wall-clock）。申告 fps が実測とズレる環境や
        # 描画が重い環境で「1.5 秒のつもりが 3 秒」になる時間の伸びを防ぐ（ゲート2指摘）。
        # コンテナに書く fps は申告値のままなので再生速度は多少ズレ得るが、
        # extract.py はフレーム単位処理のため学習特徴には影響しない。
        frames_written = 0
        deadline = time.monotonic() + duration
        try:
            while time.monotonic() < deadline:
                ok, frame = cap.read()
                if not ok:
                    break  # カメラ停止。書けた分をどう扱うかは下の検証が決める
                writer.write(frame)  # 生フレーム（オーバーレイなし）を保存
                frames_written += 1
                # 録画中の表示は cv2 だけの軽量版。PIL 変換はフレームあたり数十 ms
                # かかり、録画ループの取りこぼしを増やすため録画中は使わない。
                disp = cv2.flip(frame, 1)
                cv2.circle(disp, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(disp, "REC", (50, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                _show(window, disp)
        finally:
            writer.release()

        if not _clip_is_valid(tmp_path, frames_written):
            # .rec_ のまま残して採用しない（visible_glob により全走査から除外される）。
            # 壊れた mp4 が「撮れたつもり」でデータセットに混入するのが最悪の事故。
            print(f"[fail] 録画を検証できず不採用: {tmp_path.name} ({frames_written} frames)。"
                  f" SPACE で撮り直してください")
            continue
        tmp_path.rename(final_path)
        last_saved = final_path
        print(f"[ok] {final_path}  ({frames_written} frames / {duration:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="単語クリップの撮影ヘルパー（docs/recording.md 参照）")
    ap.add_argument("--words", type=Path, default=Path("configs/words_ja.txt"))
    ap.add_argument("--output", type=Path, default=Path("data/raw"))
    ap.add_argument("--session", default="s01", help="撮影セッション ID（例 s01。日/場所を変えたら上げる）")
    ap.add_argument("--clips", type=int, default=30, help="語あたりの合計目標本数（既存分は差し引く）")
    ap.add_argument("--duration", type=float, default=1.5, help="1 クリップの録画秒数")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--only", default=None, help="撮る語をカンマ区切りで絞る（例: あ,い,う,え,お）")
    ap.add_argument("--font", default=None, help="日本語フォントのパス（未指定なら OS 候補を探索）")
    args = ap.parse_args()

    words = select_words(load_words(args.words), args.only)
    if not words:
        raise SystemExit(f"語リストが空です: {args.words}")
    if (err := naming_error(words, args.session)) is not None:
        raise SystemExit(err)

    import cv2

    font = _load_font(args.font)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"カメラ {args.camera} を開けません。")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 120:  # fps != fps は NaN 判定
        # 内蔵カメラは CAP_PROP_FPS が 0 や NaN を返すことがある。30 は撮影ガイドの
        # 推奨値（25〜30fps）。宣言 fps が実測とズレても extract.py はフレーム単位で
        # 処理するため特徴には影響しない（再生時の見た目の速度が変わるだけ）。
        fps = 30.0

    window = "lipreading-jp record"
    print(f"session={args.session}  目標 {args.clips} 本/語  {args.duration}s/クリップ  "
          f"対象 {len(words)} 語")
    try:
        for word in words:
            print(f"\n== {word} ==")  # フォントが無い環境でも語が分かるよう必ず出す
            state = _record_word(cap, word, args.output / word, args.session,
                                 args.clips, args.duration, fps, font, window)
            if state == "quit":
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("撮影を終了しました。次: python -m lipreading.extract --input data/raw --output data/processed")


if __name__ == "__main__":
    main()
