"""원본 사진/영상 -> 학습용 이미지 + 분할표(split.csv).

입력 폴더 구조 (docs/데이터수집_가이드.md 참고)
    data/raw/<class>/<촬영자_장소>/<병ID>/  안에 사진(.jpg/.png/.heic) 또는 영상(.mp4/.mov)
    <class> 는 labeled(라벨 있음) / unlabeled(라벨 제거됨)

핵심: 같은 병(촬영자/병ID)의 사진은 반드시 같은 split에 들어간다.
같은 병의 비슷한 프레임이 train과 test에 섞이면 성능이 부풀려지기 때문(데이터 누수).

사용 예
    python prepare_data.py                         # 병 단위 무작위 분할 70/15/15
    python prepare_data.py --test-collectors 주표_학교   # 이 세션 데이터 전체를 test로 (처음 보는 장소 일반화)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from common import CLASSES, load_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

try:  # 아이폰 HEIC 사진 지원 (pip install pillow-heif)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def resize_long(img: Image.Image, long_side: int) -> Image.Image:
    w, h = img.size
    s = long_side / max(w, h)
    return img if s >= 1 else img.resize((round(w * s), round(h * s)), Image.LANCZOS)


def extract_frames(video: Path, every_sec: float, max_frames: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [경고] 영상을 열 수 없음(HEVC일 수 있음, H.264로 촬영 권장): {video}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * every_sec))
    i = n = 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            n += 1
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--long-side", type=int, default=640, help="저장 시 긴 변 크기(학습 속도용)")
    ap.add_argument("--every-sec", type=float, default=0.5, help="영상에서 몇 초마다 한 프레임 뽑을지")
    ap.add_argument("--max-frames", type=int, default=30, help="영상 1개당 최대 프레임 수")
    ap.add_argument("--test-collectors", nargs="*", default=[], help="test로만 쓸 촬영자 이름")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--exclude-collectors", nargs="*", default=[],
                    help="학습에서 뺄 세션 (예: 짝이 아직 없는 주표_집)")
    ap.add_argument("--folds", type=int, default=5, help="병 단위 교차검증 fold 수 (0이면 사용 안 함)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    rows = []
    for label, cls in enumerate(CLASSES):
        for f in sorted((raw / cls).rglob("*")):
            ext = f.suffix.lower()
            if ext not in IMG_EXT | VID_EXT:
                continue
            rel = f.relative_to(raw / cls).parts
            collector = rel[0] if len(rel) > 1 else "unknown"
            if collector in args.exclude_collectors:
                continue
            bottle = rel[1] if len(rel) > 2 else f.stem
            # 그룹 = 촬영자/병ID. 같은 병을 여러 장소(태현_식탁, 태현_책상)에서 찍어도 한 그룹으로 묶여
            # train/val/test에 나뉘어 들어가지 않는다. (병 ID는 촬영자 안에서 고유하게)
            group = f"{collector.split('_')[0]}/{bottle}"
            dst_dir = out / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{collector}__{bottle}__{f.stem}"

            if ext in IMG_EXT:
                try:
                    imgs = [load_image(f)]
                except Exception as e:  # noqa: BLE001
                    print(f"  [경고] 이미지를 읽을 수 없음: {f} ({e})")
                    continue
            else:
                imgs = (im for im in extract_frames(f, args.every_sec, args.max_frames))

            for k, img in enumerate(imgs):
                dst = dst_dir / (f"{stem}.jpg" if ext in IMG_EXT else f"{stem}_f{k:03d}.jpg")
                resize_long(img, args.long_side).save(dst, quality=92)
                rows.append(dict(path=str(dst).replace("\\", "/"), label=label, cls=cls,
                                 collector=collector, group=group,
                                 source="video" if ext in VID_EXT else "photo"))

    if not rows:
        raise SystemExit(f"{raw} 에서 데이터를 찾지 못했습니다. 폴더 구조를 확인하세요.")
    df = pd.DataFrame(rows)

    # ---- 병(group) 단위 분할
    rng = random.Random(args.seed)
    df["split"] = ""
    is_test_col = df["collector"].isin(args.test_collectors)
    df.loc[is_test_col, "split"] = "test"
    groups = sorted(df.loc[~is_test_col, "group"].unique())
    rng.shuffle(groups)
    n = len(groups)
    n_val = max(1, round(n * args.val_ratio))
    n_test = 0 if args.test_collectors else max(1, round(n * args.test_ratio))
    test_g, val_g = set(groups[:n_test]), set(groups[n_test:n_test + n_val])
    rest = df["split"] == ""
    df.loc[rest & df["group"].isin(test_g), "split"] = "test"
    df.loc[rest & df["group"].isin(val_g), "split"] = "val"
    df.loc[df["split"] == "", "split"] = "train"

    # ---- 병 단위 K-Fold: 병(그룹)마다 fold 번호를 하나 준다.
    # 짝이 있는 병(두 클래스 모두)을 먼저 고르게 나누고, 한쪽 클래스만 있는 병은 그 뒤에 나눈다.
    if args.folds > 0:
        kinds = df.groupby("group")["cls"].nunique()
        paired = sorted(kinds[kinds == 2].index)
        single = sorted(kinds[kinds == 1].index)
        rng_f = random.Random(args.seed)
        rng_f.shuffle(paired)
        rng_f.shuffle(single)
        fold_of = {g: i % args.folds for i, g in enumerate(paired + single)}
        df["fold"] = df["group"].map(fold_of)

    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/split.csv", index=False, encoding="utf-8-sig")

    print("\n=== 분할 결과 (이미지 수) ===")
    print(pd.crosstab(df["split"], df["cls"], margins=True))
    print("\n=== 분할 결과 (병 수) ===")
    print(df.groupby("split")["group"].nunique())
    if args.folds > 0:
        print(f"\n=== 병 단위 {args.folds}-Fold 교차검증 ===")
        for k, d in df.groupby("fold"):
            n = d["cls"].value_counts()
            print(f"  fold {k}: 라벨있음 {n.get('labeled', 0):>3} / 라벨제거 {n.get('unlabeled', 0):>3}"
                  f"  병: {', '.join(sorted(d['group'].unique()))}")
    print("\n=== 촬영자별 이미지 수 ===")
    print(pd.crosstab(df["collector"], df["cls"]))
    print("\n저장: data/split.csv")


if __name__ == "__main__":
    main()
