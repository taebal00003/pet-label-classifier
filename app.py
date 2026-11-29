"""로컬 웹앱 데모: 페트병 라벨 제거 여부 판별 (서버 불필요, 내 PC에서 실행).

실행
    python app.py                 # 또는 run_app.bat 더블클릭 -> 브라우저에서 http://127.0.0.1:7860
    python app.py --ckpt models/best.pt   # 다른 체크포인트 사용
탭 1 영상: 방금 찍은 영상 업로드 -> 프레임별 확률 그래프 + 종합 판정 + Grad-CAM  (최종 발표 데모용)
탭 2 사진: 웹캠 촬영 또는 사진 업로드 -> 판정 + 확률 + Grad-CAM
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from common import CLASS_KR, CLASSES, GradCAM, build_model, build_transform, overlay_cam

try:  # 아이폰 HEIC 사진 업로드 지원 (pip install pillow-heif)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

import os
os.chdir(Path(__file__).resolve().parent)  # 어디서 실행해도 models/ 경로를 찾도록
DEFAULT_CKPT ="models/final.pt" if Path("models/final.pt").exists() else "models/best.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="final.pt = 모든 병으로 학습한 데모용 모델")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--threshold", type=float, default=0.5, help="'라벨 제거됨'으로 판정할 확률 기준")
ap.add_argument("--margin", type=float, default=0.15, help="기준 ± 이 값 안쪽은 '애매함'으로 표시")
ap.add_argument("--no-browser", action="store_true")
ap.add_argument("--lan", action="store_true", help="같은 와이파이의 휴대폰에서도 접속 가능하게 실행")
ap.add_argument("--share", action="store_true",
                help="Gradio 임시 공개 링크(https://xxxx.gradio.live, 72시간) 생성: 다른 와이파이에서도 접속 가능")
args = ap.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(args.ckpt, map_location=device)
cfg = ck["config"]
model, _, cam_layer = build_model(cfg["model"], cfg["mode"])
model.load_state_dict(ck["state_dict"])
model.to(device).eval()
cam = GradCAM(model, cam_layer)
tf = build_transform("none", cfg["img_size"], train=False)
MODEL_INFO = (f"모델: {cfg['model']} · {cfg['mode']} · 증강 {cfg['aug']} · 입력 {cfg['img_size']}px · "
              f"{Path(args.ckpt).name} · 장치 {device.type.upper()}")

COLORS = {"ok": ("#e8f6ee", "#1f8a4c"), "bad": ("#fdecec", "#c93b3b"), "unsure": ("#fff6e0", "#b07800")}


def verdict_card(p_unlabeled: float, sub: str = "") -> str:
    """판정 결과를 색깔 카드(HTML)로. 기준 근처면 '애매함'으로 다시 찍기를 권한다."""
    if abs(p_unlabeled - args.threshold) < args.margin:
        kind, icon, head = "unsure", "🤔", "애매해요: 병 전체가 보이게 다시 찍어 주세요"
        conf = max(p_unlabeled, 1 - p_unlabeled)
    elif p_unlabeled >= args.threshold:
        kind, icon, head, conf = "ok", "✅", "라벨 제거됨: 그대로 분리배출하면 돼요", p_unlabeled
    else:
        kind, icon, head, conf = "bad", "⚠️", "라벨이 붙어 있어요: 라벨을 떼고 버려 주세요", 1 - p_unlabeled
    bg, fg = COLORS[kind]
    return (f'<div style="background:{bg};border-left:8px solid {fg};border-radius:10px;padding:18px 22px">'
            f'<div style="font-size:26px;font-weight:700;color:{fg}">{icon} {head}</div>'
            f'<div style="font-size:16px;margin-top:6px;color:#333">확신도 <b>{conf:.1%}</b>'
            f'{" · " + sub if sub else ""}</div></div>')


def to_label(p_unlabeled: float):
    return {CLASS_KR[CLASSES[0]]: 1 - p_unlabeled, CLASS_KR[CLASSES[1]]: p_unlabeled}


@torch.no_grad()
def predict_batch(imgs):
    out = []
    for i in range(0, len(imgs), 16):
        x = torch.stack([tf(im) for im in imgs[i:i + 16]]).to(device)
        out.append(model(x).softmax(1)[:, 1].cpu())
    return torch.cat(out).numpy()


def on_image(img: Image.Image | None):
    if img is None:
        return "", None, None
    img = ImageOps.exif_transpose(img).convert("RGB")
    probs, heat = cam(tf(img).unsqueeze(0).to(device))
    p = float(probs[1])
    return verdict_card(p), to_label(p), overlay_cam(img, heat, cfg["img_size"])


def read_frames(path: str, n_frames: int):
    """영상에서 n개 프레임을 시간 순서대로 고르게 뽑는다. (휴대폰 세로 영상 회전은 OpenCV가 자동 처리)"""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    allf = []
    while True:  # 프레임 수 정보가 부정확한 영상(웹캠 녹화 등)도 있어 끝까지 읽는다
        ok, f = cap.read()
        if not ok:
            break
        allf.append(f)
    cap.release()
    if not allf:
        return [], []
    idx = np.unique(np.linspace(0, len(allf) - 1, min(n_frames, len(allf))).astype(int))
    frames = [Image.fromarray(cv2.cvtColor(allf[i], cv2.COLOR_BGR2RGB)) for i in idx]
    return frames, list(idx / fps)


def on_video(path: str | None, n_frames: int):
    if not path:
        return "", None, None, None
    t0 = time.time()
    frames, times = read_frames(path, int(n_frames))
    if not frames:
        msg = ('<div style="padding:16px;background:#fdecec;border-radius:10px">영상을 읽지 못했어요. '
               "mp4(H.264)나 mov로 다시 올려 주세요.</div>")
        return msg, None, None, None

    p = predict_batch(frames)
    mean_p = float(p.mean())
    votes = int((p >= args.threshold).sum())
    sub = (f"프레임 {len(p)}개 중 라벨 제거됨 {votes}개 / 라벨 있음 {len(p) - votes}개 "
           f"(평균 확률로 종합) · {time.time() - t0:.1f}초")
    plot = pd.DataFrame({"시간(초)": np.round(times, 2), "라벨 제거됨 확률": p})

    # 가장 확실한 프레임 / 가장 애매한 프레임의 Grad-CAM
    picks = [("가장 확실한 프레임", int(np.argmax(np.abs(p - 0.5)))),
             ("가장 애매한 프레임", int(np.argmin(np.abs(p - 0.5))))]
    gallery = []
    for name, i in picks:
        pr, heat = cam(tf(frames[i]).unsqueeze(0).to(device))
        gallery.append((overlay_cam(frames[i], heat, cfg["img_size"]),
                        f"{name} · {times[i]:.1f}초 · 라벨 제거됨 {pr[1]:.0%}"))
    return verdict_card(mean_p, sub), to_label(mean_p), plot, gallery


HELP = """
**촬영 팁**: 병 **전체**(특히 몸통 가운데)가 화면에 들어오게, 병 주위를 천천히 돌면서 3~5초 찍어 주세요.
뚜껑만 크게 찍힌 프레임은 라벨이 안 보여서 틀리기 쉬워요.
"""

with gr.Blocks(title="페트병 라벨 판별기") as demo:
    gr.Markdown("# ♻️ 페트병 라벨 판별기\n페트병을 찍으면 **라벨이 제거되었는지** 알려 줍니다.  "
                "(5조 · 컴퓨터비전응용)")
    with gr.Tab("🎬 영상"):
        with gr.Row():
            with gr.Column(scale=1):
                vid = gr.File(label="방금 찍은 영상 올리기 (mp4 · mov · webm)", file_types=["video"],
                              type="filepath")
                nf = gr.Slider(8, 48, value=24, step=1, label="분석할 프레임 수")
                vbtn = gr.Button("영상 판별하기", variant="primary", size="lg")
                gr.Markdown(HELP)
            with gr.Column(scale=1):
                v_txt = gr.HTML()
                v_lbl = gr.Label(num_top_classes=2, label="종합 확률 (프레임 평균)")
        v_plot = gr.LinePlot(x="시간(초)", y="라벨 제거됨 확률", y_lim=[0, 1],
                             label="프레임별 '라벨 제거됨' 확률 (0.5 위 = 제거됨)")
        v_gal = gr.Gallery(label="Grad-CAM: 빨간 곳 = 모델이 보고 판단한 부분", columns=2, height=360)
        vbtn.click(on_video, [vid, nf], [v_txt, v_lbl, v_plot, v_gal])
        vid.upload(on_video, [vid, nf], [v_txt, v_lbl, v_plot, v_gal])

    with gr.Tab("📷 사진"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(sources=["upload", "webcam"], type="pil", label="페트병 사진")
                btn = gr.Button("판별하기", variant="primary", size="lg")
            with gr.Column():
                out_txt = gr.HTML()
                out_lbl = gr.Label(num_top_classes=2, label="클래스 확률")
                out_cam = gr.Image(label="Grad-CAM (모델이 주목한 영역)")
        btn.click(on_image, inp, [out_txt, out_lbl, out_cam])
        inp.change(on_image, inp, [out_txt, out_lbl, out_cam])

    gr.Markdown(f"<sub>{MODEL_INFO}</sub>")

if __name__ == "__main__":
    import socket

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    port = args.port
    for cand in range(args.port, args.port + 20):  # 포트가 사용 중이면 다음 빈 포트로
        with socket.socket() as c:  # 이미 다른 앱(예: 먼저 켠 웹앱)이 쓰고 있으면 건너뜀
            if c.connect_ex(("127.0.0.1", cand)) == 0:
                continue
        with socket.socket() as s:
            try:
                s.bind((host, cand))  # 윈도우가 예약한 포트도 여기서 걸러짐
                port = cand
                break
            except OSError:
                continue
    if port != args.port:
        print(f"{args.port}번 포트가 사용 중이라 {port}번으로 실행합니다 -> http://127.0.0.1:{port}")
    if args.lan:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # 실제로 보내지는 않음. 이 PC의 와이파이 IP를 알아내는 용도
            ip = s.getsockname()[0]
        print("=" * 60)
        print(f"  휴대폰(같은 와이파이)에서 접속: http://{ip}:{port}")
        print(f"  이 PC에서 접속:                 http://127.0.0.1:{port}")
        print("=" * 60)
    demo.launch(server_name=host, server_port=port, inbrowser=not args.no_browser, share=args.share)
