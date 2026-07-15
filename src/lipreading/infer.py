"""学習済みモデルで推論する（Web カメラ or 動画ファイル）。

例:
    python -m lipreading.infer --model runs/best.pt --source 0
    python -m lipreading.infer --model runs/best.pt --source clip.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .eval import load_checkpoint  # 特徴バージョン照合込みのロード経路（eval.py 参照）
from .extract import extract_clip
from .sequence import resample_sequence


def predict(model, inv, seq_len: int, feat: np.ndarray, topk: int = 3) -> list[tuple[str, float]]:
    x = torch.from_numpy(resample_sequence(feat, seq_len)).unsqueeze(0)  # (1, T, D)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    k = min(topk, probs.numel())
    vals, idx = probs.topk(k)
    return [(inv[int(i)], float(v)) for v, i in zip(vals, idx)]


def main() -> None:
    ap = argparse.ArgumentParser(description="口唇読み取りの推論")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", default="0", help="Webカメラ番号 or 動画パス")
    args = ap.parse_args()

    import mediapipe as mp

    model, label_map, seq_len = load_checkpoint(args.model)
    inv = {v: k for k, v in label_map.items()}
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )

    # 動画ファイルなら 1 本を推論。Web カメラなら一定フレームを溜めて逐次推論。
    if Path(str(args.source)).exists():
        feat = extract_clip(Path(str(args.source)), face_mesh)
        if feat.shape[0] == 0:
            raise SystemExit("顔を検出できませんでした。")
        for word, p in predict(model, inv, seq_len, feat):
            print(f"{word}\t{p:.3f}")
    else:
        _run_webcam(model, inv, seq_len, int(args.source), face_mesh)
    face_mesh.close()


def _run_webcam(model, inv, seq_len, cam_index: int, face_mesh, window: int = 32) -> None:
    import cv2

    # 特徴の作り方は extract.py と完全に同一でなければならない（学習と推論の特徴が
    # ズレると精度が静かに崩壊する）ため、共通関数に寄せてある。ここで座標変換を
    # 書かないこと。landmarks.py 参照。
    from .landmarks import lip_feature_from_face_landmarks

    cap = cv2.VideoCapture(cam_index)
    buf: list[np.ndarray] = []
    print("Web カメラ推論中。q で終了。")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            feat = lip_feature_from_face_landmarks(lm, w, h)
            if feat is not None:  # None = 縮退した検出。顔未検出と同じ扱いで捨てる
                buf.append(feat)
            buf = buf[-window:]
            if len(buf) >= window:
                top = predict(model, inv, seq_len, np.stack(buf))[0]
                cv2.putText(frame, f"{top[0]} {top[1]:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 160), 2)
        cv2.imshow("lipreading-jp", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
