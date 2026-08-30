# balanced_sampler.py
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterator, List, Sequence

import torch
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler[List[int]]):
    """
    Ensures each batch contains the same number of samples per concept.

    - dataset must expose: dataset.samples with "concept" per index OR dataset has get_concept(idx)
    - You pass in concepts list and per_concept (K).
    - batch_size = len(concepts) * per_concept.

    It will:
      - maintain a shuffled index list per concept
      - cycle/re-shuffle when a concept runs out (oversampling small concepts)
      - produce batches for a fixed number of steps per epoch (steps_per_epoch)

    Important: In multi-task + resampling settings, "epoch" is artificial.
    """
    def __init__(
        self,
        dataset,
        concepts: Sequence[str],
        per_concept: int,
        steps_per_epoch: int,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.concepts = [c.strip().lower() for c in concepts]
        self.per_concept = int(per_concept)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)

        self._concept2idxs = self._build_index()

        # torch generator for reproducibility
        self._g = torch.Generator()
        self._g.manual_seed(self.seed)

        # pointers per concept
        self._ptr = {c: 0 for c in self.concepts}

        # shuffle each concept pool initially
        for c in self.concepts:
            self._shuffle_inplace(self._concept2idxs[c])

    def _build_index(self) -> Dict[str, List[int]]:
        concept2idxs = defaultdict(list)
        # Assume dataset has attribute samples like in PP2PairDataset
        for i, s in enumerate(self.dataset.samples):
            concept2idxs[str(s["concept"]).strip().lower()].append(i)

        # Validate
        missing = [c for c in self.concepts if len(concept2idxs[c]) == 0]
        if missing:
            raise ValueError(f"No samples found for concepts: {missing}")

        return {c: concept2idxs[c] for c in self.concepts}

    def _shuffle_inplace(self, idxs: List[int]) -> None:
        perm = torch.randperm(len(idxs), generator=self._g).tolist()
        tmp = [idxs[i] for i in perm]
        idxs[:] = tmp

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.steps_per_epoch):
            batch = []
            for c in self.concepts:
                idxs = self._concept2idxs[c]
                need = self.per_concept
                while need > 0:
                    ptr = self._ptr[c]
                    remain = len(idxs) - ptr
                    if remain <= 0:
                        # reshuffle + reset pointer (cycle)
                        self._shuffle_inplace(idxs)
                        self._ptr[c] = 0
                        ptr = 0
                        remain = len(idxs)

                    take = min(need, remain)
                    batch.extend(idxs[ptr:ptr + take])
                    self._ptr[c] += take
                    need -= take
            yield batch