"""단일 실험: 모델 학습 -> 검증셋 기준 best 저장 -> 테스트셋 평가.

사용 예
    python train.py --model resnet18 --mode finetune
    python train.py --model simplecnn --mode scratch --epochs 30
결과는 runs/<이름>/ 에 저장된다 (best.pt, history.csv, metrics.json, 학습곡선, 혼동행렬).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader  # noqa: E402

from common import (CLASSES, MODEL_NAMES, MODES, ImageDataset, build_model,  # noqa: E402
                    build_transform, count_params)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class Config:
    model: str = "resnet18"
    mode: str = "finetune"
    img_size: int = 224
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-3            # head(분류기) 학습률
    backbone_lr: float = 1e-4   # finetune 시 백본 학습률
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    optimizer: str = "adamw"    # adamw | sgd (옵티마이저 비교 실험용, SGD는 momentum 0.9)
    train_frac: float = 1.0     # 학습 데이터 양 실험용 (병 단위로 줄임)
    seed: int = 0
    fold: int = -1              # 0 이상이면 병 단위 K-Fold: 이 fold가 test, 다음 fold가 val, 나머지가 train
    all_data: int = 0           # 1이면 데모용 최종 모델: 모든 데이터로 학습, 검증/테스트 없이 마지막 epoch 저장
    split_csv: str = "data/split.csv"
    out_root: str = "runs"
    name: str = ""
    num_workers: int = 2

    def run_name(self):
        return self.name or (f"{self.model}-{self.mode}-s{self.img_size}"
                             f"-f{self.train_frac:g}-seed{self.seed}"
                             + (f"-k{self.fold}" if self.fold >= 0 else "")
                             + ("-ALL" if self.all_data else ""))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subsample_groups(df, frac, seed):
    if frac >= 1:
        return df
    groups = sorted(df["group"].unique())
    random.Random(seed).shuffle(groups)
    keep = set(groups[:max(2, round(len(groups) * frac))])
    return df[df["group"].isin(keep)]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        probs.append(out.float().softmax(1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def compute_metrics(prob, y, thr=0.5):
    pred = (prob >= thr).astype(int)
    m = dict(acc=accuracy_score(y, pred),
             precision=precision_score(y, pred, zero_division=0),
             recall=recall_score(y, pred, zero_division=0),
             f1=f1_score(y, pred, zero_division=0))
    m["auc"] = roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan")
    return m


def cpu_latency_ms(model, img_size, n=30):
    """웹앱은 노트북 CPU에서도 돌아야 하므로 CPU 단일 이미지 추론 시간을 잰다."""
    m = model.to("cpu").eval()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t = time.perf_counter()
        for _ in range(n):
            m(x)
    return (time.perf_counter() - t) / n * 1000


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_root) / cfg.run_name()
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg.split_csv)
    if cfg.all_data:  # 실험(K-Fold)으로 설정을 정한 뒤, 데모용으로 모든 병을 학습에 사용
        tr_df, va_df, te_df = df, df.iloc[:0], df.iloc[:0]
    elif cfg.fold >= 0:
        k = int(df["fold"].max()) + 1
        val_fold = (cfg.fold + 1) % k
        tr_df = df[~df["fold"].isin([cfg.fold, val_fold])]
        va_df, te_df = df[df["fold"] == val_fold], df[df["fold"] == cfg.fold]
    else:
        tr_df, va_df, te_df = df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]
    tr_df = subsample_groups(tr_df, cfg.train_frac, cfg.seed)

    def loader(d, train):
        ds = ImageDataset(d, build_transform(cfg.img_size))
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)

    tr_ld, va_ld, te_ld = loader(tr_df, True), loader(va_df, False), loader(te_df, False)

    model, head_params, _ = build_model(cfg.model, cfg.mode)
    model.to(device)
    head_ids = {id(p) for p in head_params}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": [p for p in head_params if p.requires_grad], "lr": cfg.lr}]
    if backbone:
        # 사전학습 백본은 작은 학습률로 조금만 조정, scratch는 전체를 같은 학습률로
        groups.append({"params": backbone, "lr": cfg.backbone_lr if cfg.mode == "finetune" else cfg.lr})
    if cfg.optimizer == "sgd":
        opt = torch.optim.SGD(groups, momentum=0.9, weight_decay=cfg.weight_decay)
    else:
        opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    hist, best_key, t0 = [], (-1, 0), time.time()
    for ep in range(1, cfg.epochs + 1):
        model.train()
        tot = correct = loss_sum = 0
        for x, y in tr_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            tot += len(y)
        sched.step()

        if cfg.all_data:
            hist.append(dict(epoch=ep, train_loss=loss_sum / tot, train_acc=correct / tot))
            print(f"[{cfg.run_name()}] ep{ep:02d} train_loss={loss_sum / tot:.4f} acc={correct / tot:.3f}")
            continue
        vp, vy = predict(model, va_ld, device)
        vm = compute_metrics(vp, vy)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(vp).clamp(1e-6, 1 - 1e-6),
                                                         torch.tensor(vy, dtype=torch.float32)))
        hist.append(dict(epoch=ep, train_loss=loss_sum / tot, train_acc=correct / tot,
                         val_loss=vloss, val_acc=vm["acc"], val_f1=vm["f1"]))
        print(f"[{cfg.run_name()}] ep{ep:02d} train_loss={loss_sum / tot:.4f} acc={correct / tot:.3f}"
              f" | val_loss={vloss:.4f} acc={vm['acc']:.3f} f1={vm['f1']:.3f}")
        key = (vm["acc"], -vloss)  # 검증 정확도 우선, 같으면 손실이 낮은 쪽
        if key > best_key:
            best_key = key
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "classes": CLASSES,
                        "epoch": ep}, out / "best.pt")
    train_sec = time.time() - t0
    if cfg.all_data:
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "classes": CLASSES,
                    "epoch": cfg.epochs}, out / "best.pt")
        result = dict(**asdict(cfg), run=cfg.run_name(), n_train=len(tr_df), train_sec=train_sec,
                      cpu_ms=cpu_latency_ms(model, cfg.img_size))
        (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(f"[{cfg.run_name()}] 저장: {out / 'best.pt'}")
        return result

    # ---- 테스트 평가 (best 가중치)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["state_dict"])
    tp, ty = predict(model, te_ld, device)
    tm = compute_metrics(tp, ty)
    total, trainable = count_params(model)
    result = dict(**asdict(cfg), run=cfg.run_name(),
                  n_train=len(tr_df), n_val=len(va_df), n_test=len(te_df),
                  best_epoch=int(np.argmax([h["val_acc"] for h in hist]) + 1),
                  val_acc=best_key[0], val_loss=-best_key[1],
                  **{f"test_{k}": v for k, v in tm.items()},
                  params_total=total, params_trainable=trainable,
                  train_sec=train_sec, cpu_ms=cpu_latency_ms(model, cfg.img_size))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    pd.DataFrame({"path": te_df["path"].values, "label": ty, "prob_unlabeled": tp}).to_csv(
        out / "test_predictions.csv", index=False)
    plot_run(hist, confusion_matrix(ty, (tp >= 0.5).astype(int), labels=[0, 1]), out, cfg.run_name())
    print(f"[{cfg.run_name()}] TEST acc={tm['acc']:.4f} f1={tm['f1']:.4f} auc={tm['auc']:.4f}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def plot_run(hist, cm, out, title):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train")
    ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].set_title("손실(loss)")
    ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train")
    ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].set_title("정확도(accuracy)")
    ax[1].legend()
    ax[2].imshow(cm, cmap="Blues")
    names = ["라벨 있음", "라벨 제거됨"]
    ax[2].set_xticks([0, 1], names)
    ax[2].set_yticks([0, 1], names)
    ax[2].set_xlabel("예측")
    ax[2].set_ylabel("정답")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax[2].set_title("테스트 혼동행렬")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser()
    d = Config()
    ap.add_argument("--model", choices=MODEL_NAMES, default=d.model)
    ap.add_argument("--mode", choices=MODES, default=d.mode)
    ap.add_argument("--optimizer", choices=["adamw", "sgd"], default=d.optimizer)
    for k in ["img_size", "epochs", "batch_size", "seed", "num_workers", "fold", "all_data"]:
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=getattr(d, k))
    for k in ["lr", "backbone_lr", "weight_decay", "label_smoothing", "train_frac"]:
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=getattr(d, k))
    for k in ["split_csv", "out_root", "name"]:
        ap.add_argument(f"--{k.replace('_', '-')}", default=getattr(d, k))
    return Config(**vars(ap.parse_args()))


if __name__ == "__main__":
    run(parse_args())
