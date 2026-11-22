from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

# 서버가 KLAVA_CKPT 없이 띄울 때 읽는 체크포인트(KLaVA-2).
# 학습 서버의 runs/<실행 이름>/ckpts/fin 구조를 맥에서도 그대로 쓴다.
DEFAULT_KLAVA_CKPT = REPO_ROOT / "runs" / "klava_dpo_zoompatch_c1106" / "ckpts" / "fin"


def repo_path(*parts: str) -> str:
    """저장소 루트를 기준으로 경로를 만들어 문자열로 반환한다."""
    return str(REPO_ROOT.joinpath(*parts))
