"""record.py の純ロジックのテスト（cv2/Pillow 非依存。CI で実行される）。

UI 層（カメラ・録画ループ）は Web カメラ必須のため単体テスト対象外
（record.py のモジュール構成コメント参照）。
"""

import pytest

from lipreading.fsutil import visible_glob
from lipreading.record import (
    REJECTED_DIR,
    _accepted_count,
    _known_names,
    clip_filename,
    load_words,
    naming_error,
    next_clip_index,
    select_words,
)


def _write_words(tmp_path, text):
    p = tmp_path / "words.txt"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_words_skips_comments_blanks_and_dupes(tmp_path):
    p = _write_words(tmp_path, "# コメント\n\nあ\n い \nあ\nはい\n")
    assert load_words(p) == ["あ", "い", "はい"]  # 順序保持・空白除去・重複は先勝ち


def test_clip_filename_zero_pad():
    assert clip_filename("あ", "s01", 7) == "あ_s01_007.mp4"
    assert clip_filename("あ", "s01", 123) == "あ_s01_123.mp4"


def test_next_clip_index_empty():
    assert next_clip_index([], "あ", "s01") == 1


def test_next_clip_index_continues_from_max_without_filling_gaps():
    # 欠番（002〜004）は埋めない = 過去に reject した番号を再利用しない。
    names = ["あ_s01_001.mp4", "あ_s01_005.mp4"]
    assert next_clip_index(names, "あ", "s01") == 6


def test_next_clip_index_ignores_other_sessions():
    names = ["あ_s01_009.mp4", "あ_s02_001.mp4"]
    assert next_clip_index(names, "あ", "s02") == 2


def test_next_clip_index_does_not_confuse_similar_words():
    # 「あ」のパターンが「ありがとう_...」に誤マッチしないこと（語直後の "_" を要求）。
    names = ["ありがとう_s01_003.mp4"]
    assert next_clip_index(names, "あ", "s01") == 1
    # 逆方向: 「ありがとう」の採番が「あ」のファイルを拾わないこと。
    assert next_clip_index(["あ_s01_003.mp4"], "ありがとう", "s01") == 1


def test_next_clip_index_counts_rejected_names_when_passed():
    # 採用済み + _rejected の名前を合わせて渡す運用（_known_names）で番号が進むこと。
    names = ["あ_s01_001.mp4", "あ_s01_002.mp4"]  # 002 は _rejected 側にある想定
    assert next_clip_index(names, "あ", "s01") == 3


def test_next_clip_index_ignores_junk_names():
    names = [".rec_あ_s01_001.mp4", "あ_s01_abc.mp4", "readme.txt"]
    assert next_clip_index(names, "あ", "s01") == 1


def test_naming_error_rejects_underscore():
    assert naming_error(["あ"], "s01") is None
    assert naming_error(["あ"], "s_01") is not None  # session の "_" は採番を壊す
    assert naming_error(["は_い"], "s01") is not None  # 語の "_" も同様
    assert naming_error(["あ"], "") is not None


def test_select_words_filters_and_keeps_file_order():
    words = ["あ", "い", "う", "え", "お", "はい"]
    assert select_words(words, "お,あ") == ["あ", "お"]  # 指定順でなく words 順
    assert select_words(words, None) == words


def test_select_words_unknown_word_raises():
    # 未知の語を黙って無視すると「撮ったつもりで 1 語欠ける」ため明示エラー。
    with pytest.raises(ValueError, match="無い語"):
        select_words(["あ", "い"], "あ,ん")


# ---- 隠しファイル（録画途中の .rec_* / macOS の ._*）の回帰テスト ----
# 経緯: pathlib.Path.glob は glob.glob と違い dotfile にもマッチする。
# 当初この前提を誤り、クラッシュ残骸が採用数・抽出対象に混入し得た（fsutil.py 参照）。


def test_visible_glob_excludes_hidden_files(tmp_path):
    (tmp_path / "x.mp4").touch()
    (tmp_path / ".rec_y.mp4").touch()
    (tmp_path / "._z.mp4").touch()  # macOS AppleDouble
    assert [p.name for p in visible_glob(tmp_path, "*.mp4")] == ["x.mp4"]


def test_visible_glob_missing_dir_returns_empty(tmp_path):
    assert visible_glob(tmp_path / "nope", "*.mp4") == []


def test_accepted_count_ignores_crash_leftovers(tmp_path):
    (tmp_path / "あ_s01_001.mp4").touch()
    (tmp_path / ".rec_あ_s01_002.mp4").touch()  # クラッシュで残った録画途中ファイル
    assert _accepted_count(tmp_path) == 1


def test_known_names_include_rejected_but_not_hidden(tmp_path):
    (tmp_path / "あ_s01_001.mp4").touch()
    (tmp_path / ".rec_あ_s01_003.mp4").touch()
    rej = tmp_path / REJECTED_DIR
    rej.mkdir()
    (rej / "あ_s01_002.mp4").touch()
    names = _known_names(tmp_path)
    assert sorted(names) == ["あ_s01_001.mp4", "あ_s01_002.mp4"]
    # 採番は reject 済みの 002 も踏まえて 3（クラッシュ残骸の 003 は無視 → 上書きは
    # rename 時に .rec_ が消えるだけなので衝突しない）
    assert next_clip_index(names, "あ", "s01") == 3
