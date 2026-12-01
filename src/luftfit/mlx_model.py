"""A decoder built from MLX tensor operations for measuring prefill and KV storage."""

import math

import mlx.core as mx
from mlx.nn import Module
from mlx.utils import tree_flatten

from .spec import ModelSpec


KeyValue = tuple[mx.array, mx.array]


class Embedding(Module):
    def __init__(self, vocab: int, width: int):
        super().__init__()
        self.weight = mx.random.normal(shape=(vocab, width), scale=width ** -0.5)

    def __call__(self, ids: mx.array) -> mx.array:
        return self.weight[ids]


class Linear(Module):
    def __init__(self, input_width: int, output_width: int):
        super().__init__()
        bound = input_width ** -0.5
        self.weight = mx.random.uniform(-bound, bound, shape=(output_width, input_width))

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


class RMSNorm(Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = mx.ones((width,))

    def __call__(self, x: mx.array) -> mx.array:
        x_float = x.astype(mx.float32)
        mean_square = mx.mean(x_float * x_float, axis=-1, keepdims=True)
        scaled = x_float * mx.rsqrt(mean_square + 1e-5) * self.weight
        return scaled.astype(x.dtype)


class Block(Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        width = spec.d_model
        kv_width = spec.n_kv_heads * spec.head_dim
        self.n1 = RMSNorm(width)
        self.n2 = RMSNorm(width)
        self.q = Linear(width, width)
        self.k = Linear(width, kv_width)
        self.v = Linear(width, kv_width)
        self.o = Linear(width, width)
        self.up = Linear(width, spec.d_ff)
        self.down = Linear(spec.d_ff, width)

    def __call__(self, x: mx.array) -> tuple[mx.array, KeyValue]:
        batch, seq, width = x.shape
        spec = self.spec
        normalized = self.n1(x)
        heads_per_group = spec.n_heads // spec.n_kv_heads
        q = self.q(normalized).reshape(batch, seq, spec.n_kv_heads, heads_per_group, spec.head_dim)
        k = self.k(normalized).reshape(batch, seq, spec.n_kv_heads, spec.head_dim)
        v = self.v(normalized).reshape(batch, seq, spec.n_kv_heads, spec.head_dim)
        q = q.transpose(0, 2, 3, 1, 4)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        # Broadcast each KV head across the query heads in its group.
        transposed_keys = k[:, :, None].swapaxes(-1, -2).astype(mx.float32)
        scores = (q.astype(mx.float32) @ transposed_keys) * (spec.head_dim ** -0.5)
        positions = mx.arange(seq)
        causal = positions[None, :] <= positions[:, None]
        scores = mx.where(causal, scores, -mx.inf)
        exponentials = mx.exp(scores - mx.max(scores, axis=-1, keepdims=True))
        probabilities = exponentials / mx.sum(exponentials, axis=-1, keepdims=True)
        attention = (probabilities @ v[:, :, None].astype(mx.float32)).astype(x.dtype)
        attention = attention.reshape(batch, spec.n_heads, seq, spec.head_dim)
        x = x + self.o(attention.transpose(0, 2, 1, 3).reshape(batch, seq, width))

        hidden = self.up(self.n2(x))
        hidden_float = hidden.astype(mx.float32)
        activated = 0.5 * hidden_float * (1 + mx.erf(hidden_float / math.sqrt(2)))
        x = x + self.down(activated.astype(hidden.dtype))
        return x, (k, v)


class Decoder(Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        if (
            spec.n_heads <= 0
            or spec.n_kv_heads <= 0
            or spec.d_model % spec.n_heads
            or spec.n_heads % spec.n_kv_heads
        ):
            raise ValueError("Model width must divide into query heads, and query heads into KV groups")

        self.spec = spec
        self.emb = Embedding(spec.vocab, spec.d_model)
        self.blocks = [Block(spec) for _ in range(spec.layers)]
        self.norm = RMSNorm(spec.d_model)
        if not spec.tied_embeddings:
            self.head = Linear(spec.d_model, spec.vocab)

    def __call__(self, ids: mx.array, last_only: bool = True) -> tuple[mx.array, list[KeyValue]]:
        x = self.emb(ids)
        cache = []
        for block in self.blocks:
            x, kv = block(x)
            cache.append(kv)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        weight = self.emb.weight if self.spec.tied_embeddings else self.head.weight
        return x @ weight.T, cache


def cache_bytes(cache: list[KeyValue]) -> int:
    """Logical byte count of the stored key and value arrays."""
    return sum(key.nbytes + value.nbytes for key, value in cache)


def main() -> None:
    mx.set_default_device(mx.gpu)
    mx.random.seed(0)
    spec = ModelSpec(layers=2, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, vocab=1024)
    batch, seq = 2, 128
    model = Decoder(spec)
    tokens = mx.random.randint(0, spec.vocab, shape=(batch, seq))
    logits, cache = model(tokens)
    mx.eval(logits, cache)

    params = sum(weight.size for _, weight in tree_flatten(model.parameters()))
    print(f"Device: {mx.default_device()}")
    print(f"Logits shape: {logits.shape}")
    print(f"Parameters: {params:,} (predicted {spec.params():,})")
    print(f"KV cache: {cache_bytes(cache):,} bytes (predicted {spec.kv_bytes(batch, seq, 'float32'):,})")


if __name__ == "__main__":
    main()
