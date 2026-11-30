"""차트 분기의 입력 준비: 차트 영역만 잘라 낸 이미지.

차트 영역은 모델 없이 픽셀만 보고 찾는다. 이미지에서 가장 흔한 밝기를 배경으로 보고,
배경과 많이 다른 픽셀이 모인 가로줄과 세로줄의 범위를 차트 영역으로 삼는다.
2026-11-26 K-DTCBench 차트 40장에서 제목, 축, 범례를 포함한 차트 전체를 감쌌고,
손으로 그려 스캔한 차트(20장)는 페이지의 33%만 차지해 잘라 넣으면 비전 인코더가 보는 해상도가 약 1.65배가 된다.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from kava.paths import REPO_ROOT

# 잘라 낸 차트 이미지를 저장할 작업 폴더(runs/ 는 git에 올리지 않는다)
CHART_WORK_DIR = REPO_ROOT / "runs" / "chart"

INK_DIFF = 40           # 배경 밝기와 이만큼 넘게 다르면 칠해진 픽셀로 본다(0~255)
INK_LINE_RATIO = 0.005  # 한 줄에서 칠해진 픽셀이 이 비율을 넘어야 차트가 있는 줄로 본다
MARGIN = 0.03           # 찾은 영역 바깥에 남길 여백(원본 가로, 세로 대비)
KEEP_WHOLE = 0.9        # 영역이 원본 넓이의 90%를 넘으면 자르지 않고 원본을 그대로 쓴다



def chart_box(path: str) -> tuple[int, int, int, int] | None:
    """차트 영역의 픽셀 상자(왼쪽, 위, 오른쪽, 아래)를 여백까지 넣어 돌려준다. 자를 필요가 없으면 None."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.int16)
    height, width = gray.shape
    background = int(np.median(gray))
    ink = np.abs(gray - background) > INK_DIFF
    rows = np.where(ink.mean(axis=1) > INK_LINE_RATIO)[0]
    cols = np.where(ink.mean(axis=0) > INK_LINE_RATIO)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None

    margin_x = int(width * MARGIN)
    margin_y = int(height * MARGIN)
    left = max(0, int(cols[0]) - margin_x)
    top = max(0, int(rows[0]) - margin_y)
    right = min(width, int(cols[-1]) + 1 + margin_x)
    bottom = min(height, int(rows[-1]) + 1 + margin_y)
    if (right - left) * (bottom - top) > KEEP_WHOLE * width * height:
        return None
    return left, top, right, bottom


def crop_chart(path: str) -> str:
    """차트 영역만 잘라 저장한 이미지 경로. 자를 필요가 없으면 원본 경로를 그대로 돌려준다.

    같은 이미지는 같은 파일 이름으로 저장하므로, 멀티 턴에서 다시 불러도 한 번만 만든다.
    """
    box = chart_box(path)
    if box is None:
        return path
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    target = CHART_WORK_DIR / f"{digest}_{box[0]}_{box[1]}_{box[2]}_{box[3]}.png"
    if not target.exists():
        CHART_WORK_DIR.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            image.convert("RGB").crop(box).save(target)
    return str(target)
