# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Episode-local semantic and visual features; model imports stay optional."""

from __future__ import annotations

import io
from collections import OrderedDict
from math import isfinite

from rpent.install.require import require


class Features:
    """Cache normalized embeddings and compute image hashes on CPU."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._encoder = None
        self._vectors = OrderedDict()

    def warmup(self) -> None:
        """Load and exercise the encoder in the process serving requests."""
        self.similarity("context encoder warmup", "context encoder warmup")

    def _vector(self, text: str):
        if text not in self._vectors:
            self._vectors[text] = self._encode(text)
            if len(self._vectors) > 4096:
                self._vectors.popitem(last=False)
        self._vectors.move_to_end(text)
        return self._vectors[text]

    def _encode(self, text: str):
        if self._encoder is None:
            SentenceTransformer = require(
                "infra-skim", "sentence_transformers"
            ).SentenceTransformer

            self._encoder = SentenceTransformer(self.model, device="cpu")
        return self._encoder.encode(text, normalize_embeddings=True)

    def similarity(self, text: str, query: str) -> float:
        """Return nonnegative cosine similarity, zero for missing metadata."""
        if not text or not query:
            return 0.0
        score = float(self._vector(text) @ self._vector(query))
        if not isfinite(score):
            raise ValueError("Non-finite embedding similarity")
        return max(0.0, min(1.0, score))

    @staticmethod
    def dhash(data: bytes) -> int:
        """Compute a 64-bit image hash without changing the transmitted image."""
        Image = require("infra-skim", "PIL.Image")

        with Image.open(io.BytesIO(data)) as image:
            reduced = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = reduced.tobytes()
        return sum(
            int(pixels[row * 9 + col + 1] > pixels[row * 9 + col]) << (row * 8 + col)
            for row in range(8)
            for col in range(8)
        )
