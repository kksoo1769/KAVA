"""교사 희소 표본(무작위 표본 증류) 저장소.

교사 표본 폴더의 kd_<shard>.* 파일을 읽는다. 행마다 학습 인코딩의 라벨 위치
(위치 1부터, 라벨이 있는 위치를 오름차순으로)에 교사 분포에서 50번 복원 추출한 고유 토큰과 횟수가 있다.
목표 확률은 횟수 / 50이고, 각 위치의 라벨 id도 함께 저장되어 학습 때 정렬을 확인한다.

파일 형식(샤드마다 한 묶음):
  kd_<shard>.index.jsonl  행마다 {key, shard, pos_off, n_pos, pair_off, n_pairs}. key는 매니페스트 행의 kd_key
  kd_<shard>.nu.u8        위치마다 고유 토큰 수 (pos_off부터 n_pos개)
  kd_<shard>.lab.i32      위치마다 라벨 id (pos_off부터 n_pos개)
  kd_<shard>.ids.i32      고유 토큰 id를 위치 순서로 이어 붙인 것 (pair_off부터 n_pairs개)
  kd_<shard>.cnt.u8       ids와 같은 순서의 추출 횟수
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch

KD_ROUNDS = 50


class KDStore:
    def __init__(self, kd_dir: str):
        self.kd_dir = kd_dir
        self.index: dict[str, tuple[int, int, int, int, int]] = {}
        for path in sorted(glob.glob(os.path.join(kd_dir, "kd_*.index.jsonl"))):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        self.index[e["key"]] = (e["shard"], e["pos_off"], e["n_pos"], e["pair_off"], e["n_pairs"])
        if not self.index:
            raise FileNotFoundError(f"교사 표본 색인이 없습니다: {kd_dir}/kd_*.index.jsonl")
        self._mm: dict[int, dict[str, np.ndarray]] | None = None

    def _maps(self, shard: int) -> dict[str, np.ndarray]:
        if self._mm is None:  # DataLoader 작업자마다 따로 연다
            self._mm = {}
        if shard not in self._mm:
            base = os.path.join(self.kd_dir, f"kd_{shard}")
            self._mm[shard] = {
                "ids": np.memmap(base + ".ids.i32", dtype=np.int32, mode="r"),
                "cnt": np.memmap(base + ".cnt.u8", dtype=np.uint8, mode="r"),
                "nu": np.memmap(base + ".nu.u8", dtype=np.uint8, mode="r"),
                "lab": np.memmap(base + ".lab.i32", dtype=np.int32, mode="r"),
            }
        return self._mm[shard]

    def __contains__(self, key: str) -> bool:
        return key in self.index

    def targets(self, key: str) -> dict[str, torch.Tensor]:
        """위치별 (ids, w)를 (n_pos, K)로 채운 텐서와 라벨 id (n_pos,). K는 이 행의 최대 고유 토큰 수다."""
        shard, pos_off, n_pos, pair_off, n_pairs = self.index[key]
        m = self._maps(shard)
        nu = np.asarray(m["nu"][pos_off:pos_off + n_pos], dtype=np.int64)
        ids = np.asarray(m["ids"][pair_off:pair_off + n_pairs], dtype=np.int64)
        cnt = np.asarray(m["cnt"][pair_off:pair_off + n_pairs], dtype=np.float32)
        lab = np.asarray(m["lab"][pos_off:pos_off + n_pos], dtype=np.int64)
        if int(nu.sum()) != n_pairs:
            raise ValueError(f"교사 표본 {key}: 고유 토큰 수 합 {int(nu.sum())} != {n_pairs}")
        k = int(nu.max()) if n_pos else 1
        row = np.repeat(np.arange(n_pos), nu)
        col = np.arange(n_pairs) - np.repeat(np.cumsum(nu) - nu, nu)
        out_ids = np.zeros((n_pos, k), dtype=np.int64)
        out_w = np.zeros((n_pos, k), dtype=np.float32)
        out_ids[row, col] = ids
        out_w[row, col] = cnt / KD_ROUNDS
        return {"ids": torch.from_numpy(out_ids), "w": torch.from_numpy(out_w), "lab": torch.from_numpy(lab)}


def supervised_targets(labels: list[int] | torch.Tensor, ignore_index: int) -> list[int]:
    """모델이 학습하는 순서(한 칸 당긴 라벨, 위치 1부터)의 라벨 id 목록."""
    labels = labels.tolist() if isinstance(labels, torch.Tensor) else labels
    return [t for t in labels[1:] if t != ignore_index]
