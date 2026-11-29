"""공통 모듈: 클래스 정의, 데이터셋, 전처리/증강, 모델 생성, Grad-CAM."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms as T

# 폴더 이름(영문) -> 화면 표시 이름. 인덱스 1(unlabeled)을 양성 클래스로 본다.
CLASSES = ["labeled", "unlabeled"]
CLASS_KR = {"labeled": "라벨 있음", "unlabeled": "라벨 제거됨"}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

MODEL_NAMES = ["simplecnn", "resnet18", "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"]
MODES = ["scratch", "feature", "finetune"]
AUGS = ["none", "basic", "strong", "strong_nocolor"]


def load_image(path) -> Image.Image:
    """스마트폰 사진은 EXIF 회전 정보가 있으므로 반드시 바로잡아서 읽는다."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


# --------------------------------------------------------------------------- 전처리
def build_transform(aug: str, img_size: int, train: bool):
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if not train or aug == "none":
        return T.Compose([T.Resize(int(img_size * 1.14)), T.CenterCrop(img_size), *norm])

    ops = [T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
           T.RandomHorizontalFlip()]
    if aug in ("strong", "strong_nocolor"):
        ops += [T.RandomRotation(15),
                T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3)]
    if aug == "strong":
        # 색 변화: 조명 변화엔 강해지지만 라벨의 '색'이라는 단서를 흐릴 수도 있음 -> 실험 대상
        ops += [T.ColorJitter(0.4, 0.4, 0.4, 0.05), T.RandomGrayscale(p=0.1)]
    ops += norm
    if aug in ("strong", "strong_nocolor"):
        ops += [T.RandomErasing(p=0.25, scale=(0.02, 0.15))]
    return T.Compose(ops)


class ImageDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_image(self.paths[i])), self.labels[i]


# --------------------------------------------------------------------------- 모델
class SimpleCNN(nn.Module):
    """수업 수준의 기준(baseline) CNN: Conv-BN-ReLU-Pool x4 + GAP + FC."""

    def __init__(self, num_classes=2):
        super().__init__()
        chs = [3, 32, 64, 128, 256]
        layers = []
        for cin, cout in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                       nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, mode: str, num_classes: int = 2):
    """모델과 (head 파라미터 목록, Grad-CAM 대상 레이어)를 돌려준다.

    mode
      scratch : 무작위 초기화, 전체 학습
      feature : ImageNet 사전학습 가중치 고정, 분류기(head)만 학습
      finetune: ImageNet 사전학습 가중치에서 전체 미세조정
    """
    if name == "simplecnn":
        m = SimpleCNN(num_classes)
        return m, list(m.classifier.parameters()), m.features

    pretrained = mode != "scratch"
    if name == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head, cam_layer = m.fc, m.layer4
    elif name in ("mobilenet_v3_small", "mobilenet_v3_large"):
        m = getattr(models, name)(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        head, cam_layer = m.classifier, m.features[-1]
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        head, cam_layer = m.classifier, m.features[-1]
    else:
        raise ValueError(f"unknown model: {name}")

    if mode == "feature":
        head_ids = {id(p) for p in head.parameters()}
        for p in m.parameters():
            p.requires_grad = id(p) in head_ids
    return m, list(head.parameters()), cam_layer


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# --------------------------------------------------------------------------- Grad-CAM
class GradCAM:
    """대상 레이어의 활성값과 기울기로 클래스별 주목 영역을 계산한다."""

    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        layer.register_forward_hook(self._fwd)
        layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _i, out):
        self.acts = out

    def _bwd(self, _m, _gi, gout):
        self.grads = gout[0]

    def __call__(self, x, class_idx=None):
        """x: (1,3,H,W). 반환: (확률 배열, HxW 범위 0~1 히트맵)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.requires_grad_(True)
            logits = self.model(x)
            probs = logits.softmax(1)[0].detach().cpu().numpy()
            idx = int(probs.argmax()) if class_idx is None else class_idx
            logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return probs, cam


def overlay_cam(img: Image.Image, cam: np.ndarray, img_size: int, alpha=0.45) -> Image.Image:
    """평가용 전처리(Resize+CenterCrop)와 같은 영역에 히트맵을 겹쳐 그린다."""
    import matplotlib.cm as cm

    base = T.CenterCrop(img_size)(T.Resize(int(img_size * 1.14))(img))
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    out = Image.blend(base, Image.fromarray(heat).resize(base.size), alpha)
    return out if img_size >= 320 else out.resize((320, 320), Image.BILINEAR)  # 작은 해상도도 보기 좋게
