"""Grad-CAM 시각화: 모델이 '라벨 부분'을 보고 판단하는지 확인 (숏컷 학습 검증).

사용 예
    python gradcam_report.py --ckpt models/best.pt
결과: runs/summary/gradcam_correct.png, gradcam_wrong.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import CLASS_KR, CLASSES, GradCAM, build_model, build_transform, load_image, overlay_cam  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    cfg = ck["config"]
    model, _, layer = build_model(cfg["model"], cfg["mode"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), layer, cfg


def grid(items, title, path, ncol=4):
    if not items:
        print(f"{title}: 해당 샘플 없음")
        return
    nrow = (len(items) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.2, nrow * 3.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, txt) in zip(axes.flat, items):
        ax.imshow(img)
        ax.set_title(txt, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"저장: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--split-csv", default="data/split.csv")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="runs/summary")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, layer, cfg = load_ckpt(args.ckpt, device)
    cam = GradCAM(model, layer)
    tf = build_transform("none", cfg["img_size"], train=False)
    df = pd.read_csv(args.split_csv)
    fold = cfg.get("fold", -1)
    df = (df[df["fold"] == fold] if fold >= 0 else df[df.split == "test"]).sample(frac=1, random_state=0)

    correct, wrong = [], []
    for _, r in df.iterrows():
        if len(correct) >= args.n and len(wrong) >= args.n:
            break
        img = load_image(r.path)
        probs, heat = cam(tf(img).unsqueeze(0).to(device))
        pred = int(probs.argmax())
        txt = f"정답 {CLASS_KR[CLASSES[r.label]]} / 예측 {CLASS_KR[CLASSES[pred]]} ({probs[pred]:.2f})"
        bucket = correct if pred == r.label else wrong
        if len(bucket) < args.n:
            bucket.append((overlay_cam(img, heat, cfg["img_size"]), txt))

    Path(args.out).mkdir(parents=True, exist_ok=True)
    grid(correct, "Grad-CAM: 맞힌 예", Path(args.out) / "gradcam_correct.png")
    grid(wrong, "Grad-CAM: 틀린 예 (오류 분석용)", Path(args.out) / "gradcam_wrong.png")


if __name__ == "__main__":
    main()
