"""Tensor layout and byte counts for LuftFit's synthetic MLX decoder."""

from dataclasses import dataclass
from math import prod

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}


@dataclass(frozen=True)
class ModelSpec:
    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab: int
    tied_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def params(self) -> int:
        width = self.d_model
        kv_width = self.n_kv_heads * self.head_dim
        block_shapes = (
            (width, width), (kv_width, width), (kv_width, width), (width, width),
            (self.d_ff, width), (width, self.d_ff), (width,), (width,),
        )
        output_shapes = [(self.vocab, width), (width,)]
        if not self.tied_embeddings:
            output_shapes.append((self.vocab, width))
        return self.layers * sum(map(prod, block_shapes)) + sum(map(prod, output_shapes))

    def weight_bytes(self, dtype: str) -> int:
        return DTYPE_BYTES[dtype] * self.params()

    def kv_bytes(self, batch: int, seq: int, dtype: str) -> int:
        per_tensor = prod((batch, self.n_kv_heads, seq, self.head_dim))
        return DTYPE_BYTES[dtype] * per_tensor * self.layers * 2
