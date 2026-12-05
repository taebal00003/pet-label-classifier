# ♻️ 페트병 라벨 판별기: 사용자 정의 데이터 이미지 이진분류

스마트폰으로 직접 촬영한 페트병 이미지로 **라벨 있음 / 라벨 제거됨**을 분류하는 딥러닝 모델을 만들고, 로컬 웹앱(Gradio)으로 시연합니다.

## 폴더 구조
```
pet_label/
├── common.py            공통: 데이터셋, 전처리, 모델 생성(SimpleCNN/ResNet18/MobileNetV3/EfficientNet), Grad-CAM
├── prepare_data.py      원본 사진·영상 → 학습용 이미지 + 병 단위 분할(data/split.csv)
├── train.py             단일 실험 학습/평가
├── experiments.py       체계적 실험 E1~E4 (여러 seed 반복, 요약표·그래프 생성)
├── gradcam_report.py    Grad-CAM 시각화 (맞힌 예 / 틀린 예)
├── app.py               로컬 웹앱 데모 (사진 입력)
├── run_app.bat          웹앱 실행 (더블클릭)
├── docs/
│   ├── 데이터수집_가이드.md   팀원 공유용 촬영 가이드
│   └── PPT_구성안.md          최종발표 PPT 구성안·일정
├── data/raw/            ← 촬영한 원본을 여기에 (가이드의 폴더 구조대로)
├── runs/                실험 결과 (자동 생성)
└── models/
    ├── best.pt          실험 최고 설정의 fold-0 모델 (자동 생성)
    └── final.pt         같은 설정으로 모든 병을 학습한 데모용 모델
```

## 실행 순서
```bash
cd C:\CV\pet_label

# 0) 처음 한 번 (gradio 이외에는 torch, torchvision, opencv-python, scikit-learn, pandas, matplotlib 필요)
pip install gradio

# 1) 데이터 준비: data/raw/ 에 사진·영상을 넣은 뒤
python prepare_data.py                        # 병 단위 무작위 분할
python prepare_data.py --test-collectors 주표_학교  # (권장) 한 촬영 세션(촬영자_장소)을 통째로 test로 → 처음 보는 장소 일반화 평가

# 2) 실험 (RTX 3060 기준 전체 약 1시간, 중간에 끊겨도 다시 실행하면 이어서 진행)
python experiments.py
python experiments.py --stages E1 --seeds 0   # 빠른 확인용

# 3) Grad-CAM 시각화
python gradcam_report.py

# 4) 데모용 최종 모델: 실험으로 정한 설정 그대로, 모든 병으로 학습 (epoch는 fold별 best epoch 3~10 참고)
python train.py --model efficientnet_b0 --mode finetune --epochs 10 --all-data 1
copy runs\efficientnet_b0-finetune-s224-f1-seed0-ALL\best.pt models\final.pt

# 5) 웹앱 데모 (브라우저 자동 실행, http://127.0.0.1:7860) — run_app.bat 더블클릭도 가능
python app.py
```

### 웹앱 사용법 (최종 발표 데모)
1. 휴대폰이나 노트북 웹캠으로 **처음 보는 페트병** 사진을 찍음 (병 전체가 보이게)
2. 사진을 업로드 칸에 끌어다 놓거나 웹캠 버튼으로 바로 촬영 → 자동 판별
3. 결과: 판정 카드(✅ 라벨 제거됨 / ⚠️ 라벨 있음 / 🤔 애매함), 클래스 확률, Grad-CAM
- 확률이 0.35~0.65 사이면 '애매함'으로 표시하고 다시 촬영을 권함 (`--margin`으로 조정)

### 휴대폰에서 바로 쓰기 (같은 와이파이)
`run_app_phone.bat` 실행(= `python app.py --lan`) → 창에 나온 `http://192.168.x.x:7860` 을 휴대폰 브라우저에 입력.
업로드 칸을 누르면 휴대폰 카메라로 바로 찍어서 올릴 수 있음.
처음 실행 시 Windows 방화벽 창이 뜨면 '허용'. (휴대폰 브라우저의 웹캠 버튼은 https가 아니라서 막힐 수 있음 → 업로드 칸 사용)

## 실험 설계 요약
| 단계 | 질문 | 비교 대상 |
|---|---|---|
| E1 | 어떤 모델을 어떤 방식으로 학습할까? | SimpleCNN(scratch), ResNet18(scratch/feature/finetune), MobileNetV3-L·EfficientNet-B0(feature/finetune) |
| E3 | 입력 해상도는? | 128 / 224 / 320 |
| E4 | 데이터를 더 모으면 좋아질까? | 학습 데이터 25% / 50% / 100% |

- 모든 설정은 seed 3개로 반복해 **평균 ± 표준편차**로 비교
- 분할은 **병 단위**: 같은 병의 사진이 train/test에 섞이지 않음 (데이터 누수 방지)
- 최고 설정 선택 규칙: **검증셋(val) 정확도** 최고. 1%p 이내로 비슷하면 **CPU 추론이 빠른 모델**(데모 실용성)
- 테스트셋은 선택에 쓰지 않고 **최종 성능 보고에만** 사용 (테스트 정보 누수 방지)
- 결과물: `runs/summary/` 에 `results.csv`, `E1~E4_summary.csv`, `E1~E4.png`(그래프는 테스트 정확도), `best.json`, Grad-CAM 그림
