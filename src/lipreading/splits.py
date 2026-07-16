"""層化 train/val 分割 + セッション単位 leave-session-out 分割（純 numpy・torch 非依存）。

すべて単体テスト対象。判定ロジックを train.py に置かない理由は resolve_split の
docstring 参照（train.py は import 時に torch を引くため通常 CI でテストできない）。

【なぜ random_split ではダメか】このプロジェクトのデータは「クラス数十 × 1 クラス
数本〜数十本」という少数構成になりがちで、一様ランダム分割だと val にクラスが
1 件も入らない（= そのクラスの検証が不可能になる）・train から消える（= 学習不能）
事故が普通に起きる。クラス毎に割合を確保する層化分割で防ぐ。

【セッション単位分割（実装済み）】層化分割は「クリップが i.i.d.」を仮定するが、
同一撮影セッションのクリップは照明・距離・体調が同じで強く相関するため、train と
val に同一セッションが混ざると検証精度を過大評価する。これを防ぐため resolve_split
がセッション単位の leave-session-out 分割を行う（ファイル名規約 <語>_<session>_<連番>
が session 情報の唯一の記録。docs/recording.md 参照）。stratified_split_indices は
「セッション情報が無い / 1 セッションだけ / 由来不明クリップ混在」などのフォールバック
先として今も使われる（挙動は一切変えていない）。

【将来の地雷（16 セッション以上）】resolve_split はセッションの非空真部分集合を総当たり
して val を選ぶため、セッション数が増えると 2^n で破綻する。16 以上は ValueError で
拒否し、貪欲アルゴリズムは意図的に実装していない。理由: 未定義の貪欲は決定性・
テスト可能性を壊す。必要になった時に「決定的な」貪欲をここに定義すること。
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np


def stratified_split_indices(labels, val_split: float = 0.2,
                             seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """クラス毎に val_split 割合を val へ確保する層化分割。

    - 2 件以上あるクラスは最低 1 件を val に入れる（val 側のクラス欠落を防ぐ）。
    - 1 件しかないクラスは丸ごと train に入れる（val に回すと train からそのクラスが
      消えて学習自体が不可能になる。「検証できない」より「学習できない」方が致命的）。
    - どのクラスも train 側に最低 1 件残す。

    labels: 各サンプルのクラス ID の並び（list / ndarray）。
    返り値: (train_idx, val_idx)。両方 int64 の ndarray で、互いに素・全体を被覆する。
    """
    labels = np.asarray(labels)
    if labels.size == 0:
        raise ValueError("labels が空です。")
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split は (0, 1) で指定してください: {val_split}")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    # np.unique はソート済みを返すので、seed が同じなら結果は完全に決定的。
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        if idx.size < 2:
            train_parts.append(idx)  # 1 件クラスは train へ（docstring 参照）
            continue
        # round ではなく「最低 1、最大 n-1」でクランプ。round だと n=2, split=0.2 で
        # n_val=0 になり val からクラスが欠ける。
        n_val = int(np.clip(round(idx.size * val_split), 1, idx.size - 1))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])

    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    # クラス順に並んだままだと DataLoader(shuffle=False) の val でクラスが固まる。
    # 実害は少ないが、バッチ内クラス偏りを避けるためここでも混ぜておく。
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx.astype(np.int64), val_idx.astype(np.int64)


# セッション名の抽出は「語・session に `_` が入らない」規約が前提（record.py の
# naming_error が撮影時に強制）。この規約が崩れると session をパースできないため、
# extract 前の record 段で弾く設計になっている。
_SESSION_RE = re.compile(r"^[^_]+_([^_]+)_\d+$")


def session_of(stem: str) -> str | None:
    """`<語>_<session>_<連番>` 形式の stem から session 部分を返す。合わなければ None。

    stem は clip.stem（拡張子なしのファイル名。extract.py が .npz 名に引き継ぐ）を想定。
    合成データの `clip_000` や手動配置の規約外名は None になり、resolve_split 側で
    「セッション情報なし」として扱われる。
    """
    m = _SESSION_RE.match(stem)
    return m.group(1) if m else None


@dataclass
class SplitResult:
    """resolve_split の返り値。train.py はここから読むだけで判定ロジックを持たない。

    - train_idx / val_idx: int64 ndarray（互いに素・全体を被覆）。
    - method: "session"（セッション単位で割った）か "clip"（層化フォールバック）か。
    - val_sessions: session 分割時に val に入った session 名のソート済みリスト
      （clip 分割時は空）。
    - warnings: 人間向け警告文のリスト（train.py は `[warn]` を付けて print するだけ）。
    """

    train_idx: np.ndarray
    val_idx: np.ndarray
    method: str
    val_sessions: list[str]
    warnings: list[str]


# 総当たり可能なセッション数の上限。これを超えると 2^n が現実的でないので拒否する
# （貪欲は実装しない。理由はモジュール docstring の【将来の地雷】参照）。
_MAX_SESSIONS = 15


def resolve_split(labels, sessions, mode: str = "auto", val_split: float = 0.2,
                  seed: int = 42) -> SplitResult:
    """モード解決・分割・診断を一手に引き受ける純関数。

    判定ロジックを train.py ではなくここに置く理由: train.py は import 時に torch を
    引くため、torch 無しの通常 CI ではテストできない。分割の意思決定はすべて純 numpy の
    この関数に集約し、tests/test_splits.py で全分岐を検証する。

    引数:
    - labels: 各サンプルのクラス ID の並び（list / ndarray）。
    - sessions: 各サンプルの session 名（str | None）の並び。labels と同長。
      None は「ファイル名が規約外でセッション情報を持たない」クリップを表す。
    - mode: "auto" | "session" | "clip"。auto はデータに応じてセッション/クリップを自動選択、
      session はセッション分割を強制（不可能なら ValueError）、clip は常に従来の層化分割。
    - val_split: val に回す目安の比率。session 分割では「val クリップ数比がこれに最も近い
      セッション集合」を選ぶ基準に使う。clip 分割では従来どおりクラス毎の割合。
    - seed: クリップ分割フォールバック側でのみ使う。セッション分割は決定的なので使わない。

    エラーは ValueError で表現する（train.py 側で SystemExit に変換して良い）。
    """
    valid_modes = ("auto", "session", "clip")
    if mode not in valid_modes:
        raise ValueError(f"split モードが不正です: {mode!r}（{'/'.join(valid_modes)} のいずれか）")

    labels = np.asarray(labels)
    sessions = list(sessions)
    if labels.size == 0:
        raise ValueError("labels が空です。")
    if len(sessions) != labels.size:
        raise ValueError(
            f"labels と sessions の長さが不一致です: {labels.size} vs {len(sessions)}。"
        )
    # session 分割でも val_split を「最も近い比率」の基準に使うため、ここで一度検証する
    # （clip フォールバックの stratified_split_indices も同じ検証を持つが、session 経路は
    #  そこを通らないので手前で弾く）。
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split は (0, 1) で指定してください: {val_split}")

    def _clip_split(warnings: list[str]) -> SplitResult:
        """従来の層化分割にフォールバックする（seed はここでだけ効く）。"""
        train_idx, val_idx = stratified_split_indices(labels, val_split, seed=seed)
        return SplitResult(train_idx, val_idx, "clip", [], warnings)

    if mode == "clip":
        # clip は無条件で従来分割。混在・全 None・16 セッション以上でも動く（明示的な逃げ道）。
        return _clip_split([])

    has_str = any(s is not None for s in sessions)
    has_none = any(s is None for s in sessions)

    # --- 混在（str + None）: auto / session は停止 ---------------------------------
    # 由来不明クリップを黙って train に入れると、「本来 val セッションだったクリップを
    # 規約外の名前で置いたもの」が train に混ざるリークを検出できない。規約に揃えるか、
    # 意図的なら split: clip を選ばせる。
    if has_str and has_none:
        raise ValueError(
            "セッション名を持つクリップと持たないクリップが混在しています。"
            " 規約外の名前のクリップがあります（session をパースできない）。"
            " `<語>_<session>_<連番>.mp4` に改名して再抽出するか、split: clip を指定してください。"
        )

    # --- 全部 None（合成データ・手動配置のみ） -------------------------------------
    if not has_str:
        if mode == "session":
            raise ValueError(
                "セッション情報がありません（全クリップの名前が規約外）。"
                " セッション分割には `<語>_<session>_<連番>.mp4` 形式が必要です。"
                " split: clip を指定するか、規約に沿って撮り直してください。"
            )
        return _clip_split([
            "セッション情報が無いためクリップ単位分割にフォールバックしました。"
            " 複数セッション撮影後（ファイル名 <語>_<session>_<連番>）はセッション単位分割が自動で有効になります。"
        ])

    # ここから先は全サンプルが str の session を持つ。
    unique_sessions = sorted(set(sessions))
    n_sessions = len(unique_sessions)

    # --- 16 セッション以上: 総当たり不可 -----------------------------------------
    if n_sessions > _MAX_SESSIONS:
        raise ValueError(
            f"セッションが多すぎて総当たりできません（{n_sessions} 個 > 上限 {_MAX_SESSIONS}）。"
            " splits.py を拡張する（決定的な貪欲を定義する）か、split: clip を使ってください。"
        )

    # --- 有効セッション数 1: 分割しても同一セッション内 --------------------------
    if n_sessions == 1:
        if mode == "session":
            raise ValueError(
                "有効なセッションが 1 つしかありません。leave-session-out には最低 2 セッション必要です。"
                " 別日に s02 を撮ってください。"
            )
        return _clip_split([
            "同一セッション内でのクリップ分割です。同一セッションのクリップは照明・距離・体調が"
            "相関するため精度を過大評価します。別日に s02 を撮ってセッション分割を有効にしてください。"
        ])

    # --- 有効セッション数 2〜15: 部分集合を総当たり ------------------------------
    all_classes = set(int(c) for c in labels.tolist())
    session_to_indices: dict[str, list[int]] = {s: [] for s in unique_sessions}
    for i, s in enumerate(sessions):
        session_to_indices[s].append(i)
    per_session_class = {
        s: set(int(labels[i]) for i in idxs) for s, idxs in session_to_indices.items()
    }
    per_session_count = {s: len(idxs) for s, idxs in session_to_indices.items()}
    total = int(labels.size)

    # 候補を総当たりし、キー (比率差, val セッション数, session 名タプル) の最小を選ぶ。
    # → 「val クリップ数比が val_split に最も近い」→ 同率なら「val セッション数が少ない」
    #   → さらに同率なら「session 名の辞書順タプルが小さい」。完全に決定的（seed 不使用）。
    best_key = None
    best_val_set: set[str] | None = None
    for k in range(1, n_sessions):  # val に回す session 数（1〜n-1。真部分集合のみ）
        for combo in itertools.combinations(unique_sessions, k):  # sorted 入力なので辞書順
            val_set = set(combo)
            # 必須制約: train 側（= combo の補集合）に全クラスの支持が最低 1 残ること。
            # --only で部分セッションを撮ると「あるクラスが特定セッションにしか無い」が
            # 普通に起き、そのセッションを val にすると train からクラスが消えて学習不能になる。
            train_classes: set[int] = set()
            for s in unique_sessions:
                if s not in val_set:
                    train_classes |= per_session_class[s]
            if train_classes != all_classes:
                continue
            val_count = sum(per_session_count[s] for s in combo)
            key = (abs(val_count / total - val_split), k, combo)
            if best_key is None or key < best_key:
                best_key, best_val_set = key, val_set

    if best_val_set is None:
        # 制約を満たす分け方が一つも無い = どの単一セッションも「あるクラスを独占」している。
        # 偏っているクラス（単一セッションにしか無いクラス）を診断メッセージに含める。
        # 注意: この層はクラス ID しか持たない（語は dataset 側の情報で、train.py も
        # 「そのまま print」する規約なので ID で表現する）。
        class_to_sessions: dict[int, set[str]] = {}
        for i, s in enumerate(sessions):
            class_to_sessions.setdefault(int(labels[i]), set()).add(s)
        confined = {c: sorted(ss)[0] for c, ss in class_to_sessions.items() if len(ss) == 1}
        detail = ", ".join(f"クラス{c}→{s}" for c, s in sorted(confined.items()))
        if mode == "session":
            raise ValueError(
                "セッション分割の必須制約（train 側に全クラスが残る）を満たす分け方がありません。"
                f" 特定クラスが単一セッションに偏っています: {detail}。"
                " 偏っているクラスを別セッションでも撮ってから再試行してください。"
            )
        return _clip_split([
            "セッション分割の必須制約（train 側に全クラスが残る）を満たす分け方が無いため"
            "クリップ単位分割にフォールバックしました。"
            f" 特定クラスが単一セッションに偏っています: {detail}。"
            " セッション相関により精度を過大評価します。偏りクラスを別セッションでも撮ってください。"
        ])

    # 決まった val セッション集合でインデックスを作る。
    val_mask = np.array([s in best_val_set for s in sessions])
    val_idx = np.flatnonzero(val_mask).astype(np.int64)
    train_idx = np.flatnonzero(~val_mask).astype(np.int64)
    val_sessions = sorted(best_val_set)

    # val 支持 0 のクラスは「検証できない」だけで学習はできるので警告に留める。
    # train 欠落＝学習不能は拒否（上の必須制約）、val 欠落＝検証不能は警告、という非対称は
    # 意図的: 「検証できない」より「学習できない」方が致命的だから（stratified と同じ思想）。
    warnings: list[str] = []
    val_classes = set(int(c) for c in labels[val_idx].tolist())
    missing = sorted(all_classes - val_classes)
    if missing:
        warnings.append(
            f"val 支持 0（このセッション分割では検証できない）クラス: {missing}。"
            " 学習は続行しますが、これらのクラスの val 精度は測れません。"
        )

    return SplitResult(train_idx, val_idx, "session", val_sessions, warnings)
