"""체계적 실험 실행기. 각 설정을 여러 seed로 반복해 평균±표준편차로 비교한다.

실험 단계
  E1 모델·학습방법 비교 : 어떤 백본을 어떤 방식(scratch / feature / finetune)으로?
  E2 데이터 증강 비교   : E1 최고 설정에서 증강 none / basic / strong / strong_nocolor
  E3 입력 해상도 비교   : 128 / 224 / 320
  E4 학습 데이터 양     : 학습셋 25% / 50% / 100% (데이터를 더 모으면 좋아질까?)

사용 예
    python experiments.py                  # 전체 (E1 -> E2 -> E3 -> E4, 앞 단계 최고 설정을 이어받음)
    python experiments.py --stages E1      # 일부만
    python experiments.py --seeds 0 1 --epochs 10   # 빠르게
결과: runs/summary/ (results.csv, 단계별 요약표·그래프, best.json) + models/best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from train import Config, run  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

SUMMARY = Path("runs/summary")
FOLDS = 0  # main()에서 설정. 0보다 크면 각 설정을 병 단위 K-Fold로 모두 돌림

E1_GRID = [("simplecnn", "scratch"),
           ("resnet18", "scratch"), ("resnet18", "feature"), ("resnet18", "finetune"),
           ("mobilenet_v3_large", "feature"), ("mobilenet_v3_large", "finetune"),
           ("efficientnet_b0", "feature"), ("efficientnet_b0", "finetune")]


def run_many(cfgs, stage, all_rows):
    if FOLDS > 0:
        cfgs = [replace(c, fold=k) for c in cfgs for k in range(FOLDS)]
    rows = []
    for c in cfgs:
        done = Path(c.out_root) / c.run_name() / "metrics.json"
        if done.exists():  # 이미 끝난 실험은 건너뜀 (중간에 끊겨도 이어서 실행 가능)
            r = json.loads(done.read_text(encoding="utf-8"))
            print(f"[skip] {c.run_name()}")
        else:
            r = run(c)
        r["stage"] = stage
        rows.append(r)
        all_rows.append(r)
        pd.DataFrame(all_rows).to_csv(SUMMARY / "results.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def summarize(df, key, stage, title):
    g = (df.groupby(key)
           .agg(val_acc=("val_acc", "mean"), val_loss=("val_loss", "mean"),
                acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"),
                f1_mean=("test_f1", "mean"), f1_std=("test_f1", "std"),
                auc_mean=("test_auc", "mean"),
                cpu_ms=("cpu_ms", "mean"), params_M=("params_total", lambda s: s.mean() / 1e6),
                train_sec=("train_sec", "mean"), n=("test_acc", "count"))
           .reset_index().fillna({"acc_std": 0, "f1_std": 0}))
    g["label"] = g[key].astype(str).agg(" / ".join, axis=1) if isinstance(key, list) else g[key].astype(str)
    g.round(4).to_csv(SUMMARY / f"{stage}_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n===== {stage}: {title} =====")
    print(g.drop(columns="label").round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(max(6, len(g) * 1.3), 4.5))
    ax.bar(g["label"], g["acc_mean"], yerr=g["acc_std"], capsize=4, color="#4C72B0")
    for i, (m, s) in enumerate(zip(g["acc_mean"], g["acc_std"])):
        ax.text(i, m + s + 0.005, f"{m:.3f}", ha="center", fontsize=9)
    lo = max(0.0, g["acc_mean"].min() - g["acc_std"].max() - 0.1)
    ax.set_ylim(lo, 1.02)
    ax.set_ylabel("테스트 정확도 (평균 ± 표준편차)")
    ax.set_title(f"{stage}: {title}")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(SUMMARY / f"{stage}.png", dpi=130)
    plt.close(fig)
    return g


def pick_best(g):
    # 선택은 '검증셋'으로 한다 (테스트셋은 최종 보고에만 사용 -> 테스트 정보 누수 방지).
    # 검증 정확도 평균이 가장 높은 설정. 차이가 1%p 이내면 CPU 추론이 빠른 쪽(데모용 경량성)을 택한다.
    top = g["val_acc"].max()
    near = g[g["val_acc"] >= top - 0.01]
    return near.sort_values("cpu_ms").iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=["E1", "E2", "E3", "E4"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--split-csv", default="data/split.csv")
    ap.add_argument("--out-root", default="runs", help="결과 폴더 (예비 실험은 runs_pilot 등으로 분리)")
    ap.add_argument("--no-copy", action="store_true", help="models/best.pt 로 복사하지 않음")
    ap.add_argument("--folds", type=int, default=0,
                    help="병 단위 K-Fold 교차검증 (split.csv의 fold 열 사용). 0이면 train/val/test 분할 사용")
    args = ap.parse_args()

    global SUMMARY, FOLDS
    FOLDS = args.folds
    SUMMARY = Path(args.out_root) / "summary"
    SUMMARY.mkdir(parents=True, exist_ok=True)
    base = Config(epochs=args.epochs, split_csv=args.split_csv, out_root=args.out_root)
    best_path = SUMMARY / "best.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
    for k, v in best.items():
        base = replace(base, **{k: v})
    all_rows = []

    def save_best(**kw):
        nonlocal base
        best.update(kw)
        base = replace(base, **kw)
        best_path.write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"-> 현재 최고 설정: {best}")

    if "E1" in args.stages:
        cfgs = [replace(base, model=m, mode=md, aug="basic", img_size=224, seed=s)
                for m, md in E1_GRID for s in args.seeds]
        g = summarize(run_many(cfgs, "E1", all_rows), ["model", "mode"], "E1", "모델·학습방법 비교")
        b = pick_best(g)
        save_best(model=b["model"], mode=b["mode"])

    if "E2" in args.stages:
        cfgs = [replace(base, aug=a, seed=s) for a in ["none", "basic", "strong", "strong_nocolor"]
                for s in args.seeds]
        g = summarize(run_many(cfgs, "E2", all_rows), "aug", "E2", "데이터 증강 비교")
        save_best(aug=pick_best(g)["aug"])

    if "E3" in args.stages:
        cfgs = [replace(base, img_size=sz, seed=s) for sz in [128, 224, 320] for s in args.seeds]
        g = summarize(run_many(cfgs, "E3", all_rows), "img_size", "E3", "입력 해상도 비교")
        save_best(img_size=int(pick_best(g)["img_size"]))

    if "E4" in args.stages:
        cfgs = [replace(base, train_frac=f, seed=s) for f in [0.25, 0.5, 1.0] for s in args.seeds]
        summarize(run_many(cfgs, "E4", all_rows), "train_frac", "E4", "학습 데이터 양에 따른 성능")

    # 최종 모델: 최고 설정 중 seed 0 체크포인트를 models/best.pt 로 복사 (웹앱이 사용)
    final = replace(base, seed=args.seeds[0], train_frac=1.0, fold=0 if FOLDS > 0 else -1)
    ckpt = Path(final.out_root) / final.run_name() / "best.pt"
    if ckpt.exists() and not args.no_copy:
        Path("models").mkdir(exist_ok=True)
        shutil.copy(ckpt, "models/best.pt")
        print(f"\n최종 모델 -> models/best.pt  ({final.run_name()})")


if __name__ == "__main__":
    main()
