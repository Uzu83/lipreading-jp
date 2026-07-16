"""動画クリップから口唇ランドマーク系列を抽出して .npz に保存する。

入力レイアウト:  data/raw/<word>/<clip>.mp4
出力:            data/processed/<word>/<clip>.npz   （key="feat": (T, FEATURE_DIM),
                                                       key="version": 特徴バージョン）
                 data/processed/labels.json          （word ↔ index の対応）

MediaPipe FaceMesh でフレームごとに唇 40 点を取り、話者不変に正規化して系列化する。
正規化の中身（平行移動・回転・スケール、ピクセル座標前提）は landmarks.py に集約
してある — ここでは座標変換を書かないこと（infer.py と実装がズレる事故防止）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .fsutil import visible_glob
from .landmarks import FEATURE_DIM, FEATURE_VERSION, lip_feature_from_face_landmarks


def extract_clip(video_path: Path, face_mesh) -> np.ndarray:
    """1 クリップ → (T, FEATURE_DIM)。顔が取れないフレームはスキップ。"""
    import cv2  # 遅延 import（抽出時のみ必要）

    cap = cv2.VideoCapture(str(video_path))
    feats: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # frame.shape = (H, W, 3)。ピクセル座標への復元に W/H が必要
            # （MediaPipe の正規化座標のままだとアスペクト比で歪む。landmarks.py 参照）。
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                continue
            lm = result.multi_face_landmarks[0].landmark
            feat = lip_feature_from_face_landmarks(lm, w, h)
            if feat is None:  # 縮退した検出（顔が小さすぎる等）は顔未検出と同じ扱いで捨てる
                continue
            feats.append(feat)
    finally:
        cap.release()

    if not feats:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(feats).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="動画から口唇ランドマーク系列を抽出")
    ap.add_argument("--input", type=Path, default=Path("data/raw"))
    ap.add_argument("--output", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    import mediapipe as mp  # 遅延 import

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # "_"・"." 始まりは語として扱わない（record.py の _rejected 退避先や隠しフォルダを
    # 誤って 1 クラスとして学習してしまう事故の防止。語ディレクトリ内の _rejected は
    # 下の glob が非再帰なのでもともと見えない）。
    words = sorted(
        p.name for p in args.input.iterdir()
        if p.is_dir() and not p.name.startswith(("_", "."))
    )
    label_map = {w: i for i, w in enumerate(words)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "labels.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total = 0
    for word in words:
        out_dir = args.output / word
        out_dir.mkdir(parents=True, exist_ok=True)
        # visible_glob 必須: 素の pathlib.glob は録画途中の .rec_*.mp4（record.py の
        # 一時ファイル）や macOS の ._* まで拾ってしまう（fsutil.py 参照）。
        for clip in visible_glob(args.input / word, "*.mp4"):
            feat = extract_clip(clip, face_mesh)
            if feat.shape[0] == 0:
                print(f"[skip] 顔を検出できず: {clip}")
                continue
            # version を必ず埋める（dataset / eval が照合する。landmarks.py の不変条件）。
            np.savez_compressed(out_dir / f"{clip.stem}.npz", feat=feat, version=FEATURE_VERSION)
            total += 1
            print(f"[ok] {clip}  ->  {feat.shape}")

    face_mesh.close()
    print(f"完了: {total} クリップ / {len(words)} 単語 -> {args.output}  (特徴 v{FEATURE_VERSION})")


if __name__ == "__main__":
    main()
