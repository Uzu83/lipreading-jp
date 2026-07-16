"""splits.py のテスト（純 numpy。CI で実行される）。"""

import numpy as np
import pytest

from lipreading.splits import resolve_split, session_of, stratified_split_indices


def test_split_is_disjoint_and_complete():
    labels = [0] * 10 + [1] * 7 + [2] * 3
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    assert set(train).isdisjoint(set(val))
    assert sorted(np.concatenate([train, val]).tolist()) == list(range(len(labels)))


def test_every_class_present_in_both_sides():
    # random_split からの置き換え理由そのもの: クラス毎数本でも val からクラスが欠けない。
    labels = [0] * 5 + [1] * 3 + [2] * 2
    train, val = stratified_split_indices(labels, val_split=0.2, seed=1)
    labels = np.asarray(labels)
    assert set(labels[train].tolist()) == {0, 1, 2}
    assert set(labels[val].tolist()) == {0, 1, 2}


def test_singleton_class_goes_to_train():
    # 1 件しかないクラスは train へ（val に回すと学習不能になるため。splits.py 参照）。
    labels = [0] * 6 + [1]
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    labels = np.asarray(labels)
    assert 1 in labels[train].tolist()
    assert 1 not in labels[val].tolist()


def test_split_ratio_is_approximate():
    labels = [0] * 100 + [1] * 100
    train, val = stratified_split_indices(labels, val_split=0.2, seed=0)
    assert val.size == 40  # クラス毎 100 × 0.2 = 20 ずつ


def test_deterministic_with_seed():
    labels = list(range(5)) * 10
    a = stratified_split_indices(labels, val_split=0.2, seed=42)
    b = stratified_split_indices(labels, val_split=0.2, seed=42)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        stratified_split_indices([], val_split=0.2)
    with pytest.raises(ValueError):
        stratified_split_indices([0, 1], val_split=0.0)
    with pytest.raises(ValueError):
        stratified_split_indices([0, 1], val_split=1.0)


# ---------------------------------------------------------------------------
# session_of / resolve_split（セッション単位 leave-session-out 分割）のテスト。
# ---------------------------------------------------------------------------


def _build(spec):
    """(session, class, count) の並びから (labels, sessions) を作るテスト用ヘルパー。"""
    labels: list[int] = []
    sessions: list = []
    for s, c, n in spec:
        labels += [c] * n
        sessions += [s] * n
    return labels, sessions


def test_session_of_parses_only_the_convention():
    # 正常形式（日本語語名を含む）は session を返す。
    assert session_of("あ_s01_001") == "s01"
    assert session_of("ありがとう_s02_042") == "s02"
    # 規約外はすべて None: 合成データ名 / underscore 過少・過多 / 拡張子付き / 空文字。
    assert session_of("clip_000") is None       # `_` 1 個（session 部が無い）
    assert session_of("あ") is None              # underscore 無し
    assert session_of("あ_s01") is None          # underscore 過少
    assert session_of("あ_s01_extra_001") is None  # underscore 過多（末尾が純数字でない）
    assert session_of("あ_s01_001.mp4") is None  # stem 化されず拡張子が残っている
    assert session_of("") is None


def test_sessions_do_not_cross_train_val():
    # 4 セッション。各セッションのクリップは train か val の片側に丸ごと入る（跨がない）。
    labels, sessions = _build([(s, c, 3) for s in ["s1", "s2", "s3", "s4"] for c in (0, 1)])
    r = resolve_split(labels, sessions, mode="session", val_split=0.25, seed=0)
    assert r.method == "session"
    train_sessions = {sessions[i] for i in r.train_idx}
    val_sessions = {sessions[i] for i in r.val_idx}
    assert train_sessions.isdisjoint(val_sessions)  # セッションが両側に跨っていない
    assert set(r.train_idx.tolist()).isdisjoint(r.val_idx.tolist())


def test_subset_closest_to_val_split_is_chosen():
    # セッション毎のクリップ数を変え、val 比率が val_split に最も近い部分集合が選ばれること。
    # sizes: s1=2, s2=3, s3=5, s4=10（計 20）。全クラス各セッションにあり制約は常に満たす。
    labels, sessions = _build([
        ("s1", 0, 1), ("s1", 1, 1),
        ("s2", 0, 2), ("s2", 1, 1),
        ("s3", 0, 3), ("s3", 1, 2),
        ("s4", 0, 5), ("s4", 1, 5),
    ])
    # val_split=0.35 → 目標 7 クリップ。{s1,s3}=7 が唯一の diff 0（単一セッションでは作れない）。
    r = resolve_split(labels, sessions, mode="auto", val_split=0.35, seed=0)
    assert r.method == "session"
    assert r.val_sessions == ["s1", "s3"]
    assert r.val_idx.size == 7


def test_session_split_is_deterministic():
    # 同一入力を 2 回で完全一致（セッション分割は seed を使わず決定的）。
    labels, sessions = _build([(s, c, 3) for s in ["s1", "s2", "s3", "s4"] for c in (0, 1)])
    a = resolve_split(labels, sessions, mode="session", val_split=0.25, seed=0)
    b = resolve_split(labels, sessions, mode="session", val_split=0.25, seed=0)
    assert np.array_equal(a.train_idx, b.train_idx)
    assert np.array_equal(a.val_idx, b.val_idx)
    assert a.val_sessions == b.val_sessions
    assert a.method == b.method


def test_mixed_session_and_none_is_rejected_but_clip_works():
    # str と None の混在は auto/session で停止（由来不明クリップの黙認はリーク検出を潰す）。
    labels = [0, 0, 1, 1]
    sessions = ["s1", None, "s2", "s1"]
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="auto")
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="session")
    # clip は混在でも従来の層化分割で動く（明示的な逃げ道）。
    r = resolve_split(labels, sessions, mode="clip", val_split=0.2, seed=0)
    assert r.method == "clip"
    assert r.val_sessions == []


def test_all_none_falls_back_to_clip_or_errors():
    # 全部 None（合成データ・手動配置）: auto はクリップ分割へフォールバック + 警告。
    labels = [0, 0, 1, 1]
    sessions = [None, None, None, None]
    r = resolve_split(labels, sessions, mode="auto", val_split=0.2, seed=0)
    assert r.method == "clip"
    assert any("セッション情報が無い" in w for w in r.warnings)
    # session はセッション情報が無いので ValueError。
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="session")


def test_single_session_falls_back_with_overfit_warning():
    # 有効セッション 1: auto はクリップ分割 + 過大評価警告、session は ValueError。
    labels = [0, 0, 1, 1]
    sessions = ["s1", "s1", "s1", "s1"]
    r = resolve_split(labels, sessions, mode="auto", val_split=0.2, seed=0)
    assert r.method == "clip"
    assert any("過大評価" in w for w in r.warnings)
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="session")


def test_train_class_support_constraint_keeps_monopoly_session_in_train():
    # クラス 2 は s3 にしか無い。s3 を val にすると train からクラス 2 が消えるため、
    # 制約により s3 は必ず train 側に残る（val には選ばれない）。
    labels, sessions = _build([
        ("s1", 0, 2), ("s1", 1, 2),
        ("s2", 0, 2), ("s2", 1, 2),
        ("s3", 0, 2), ("s3", 1, 2), ("s3", 2, 4),
    ])
    r = resolve_split(labels, sessions, mode="session", val_split=0.25, seed=0)
    assert "s3" not in r.val_sessions
    labels_arr = np.asarray(labels)
    assert 2 not in labels_arr[r.val_idx].tolist()  # クラス 2 は train 側に残る


def test_no_valid_subset_falls_back_or_errors_with_class_detail():
    # どのセッションも 1 クラスを独占（各クラスが単一セッションにしかない）→ 制約を満たす
    # 分け方がゼロ。auto はクリップ分割 + 偏りクラスを含む警告、session は ValueError。
    labels, sessions = _build([("s1", 0, 3), ("s2", 1, 3), ("s3", 2, 3)])
    r = resolve_split(labels, sessions, mode="auto", val_split=0.25, seed=0)
    assert r.method == "clip"
    assert r.warnings and any("クラス0" in w for w in r.warnings)
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="session")


def test_val_zero_support_class_produces_warning():
    # s2 は部分セッション（クラス 0,1 のみ）。制約上 val に選べるのは s2 だけで、
    # val に居ないクラス 2,3 について「検証できない」警告が出る（続行はする）。
    labels, sessions = _build([
        ("s1", 0, 2), ("s1", 1, 2), ("s1", 2, 2), ("s1", 3, 2),
        ("s2", 0, 3), ("s2", 1, 3),
    ])
    r = resolve_split(labels, sessions, mode="session", val_split=0.3, seed=0)
    assert r.method == "session"
    assert r.val_sessions == ["s2"]
    assert r.warnings and any(("2" in w and "3" in w) for w in r.warnings)


def test_too_many_sessions_raises():
    # 16 セッション以上は総当たり不可で ValueError（貪欲は未実装。splits.py 参照）。
    labels, sessions = _build([(f"s{i:02d}", c, 1) for i in range(16) for c in (0, 1)])
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="auto")
    with pytest.raises(ValueError):
        resolve_split(labels, sessions, mode="session")


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        resolve_split([0, 1], ["s1", "s2"], mode="bogus")
