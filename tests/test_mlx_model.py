from math import erf, sqrt

import numpy as np
import pytest


mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten

from luftfit.mlx_model import Decoder, cache_bytes
from luftfit.spec import ModelSpec


@pytest.mark.parametrize("kv_heads,tied_embeddings", [(4, True), (2, False), (1, True)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_decoder_matches_memory_formulas(kv_heads, tied_embeddings, dtype):
    spec = ModelSpec(2, 64, 4, kv_heads, 128, 32, tied_embeddings=tied_embeddings)
    model = Decoder(spec)
    model.set_dtype(getattr(mx, dtype))
    logits, cache = model(mx.zeros((2, 11), dtype=mx.int32))
    mx.eval(logits, cache)

    weights = [weight for _, weight in tree_flatten(model.parameters())]
    assert sum(weight.size for weight in weights) == spec.params()
    assert sum(weight.nbytes for weight in weights) == spec.weight_bytes(dtype)
    assert logits.shape == (2, 1, spec.vocab)
    assert bool(mx.all(mx.isfinite(logits)).item())
    assert len(cache) == spec.layers
    assert all(key.shape == value.shape == (2, kv_heads, 11, spec.head_dim) for key, value in cache)
    assert cache_bytes(cache) == spec.kv_bytes(2, 11, dtype)


def test_decoder_is_causal():
    mx.random.seed(0)
    model = Decoder(ModelSpec(2, 64, 4, 2, 128, 32))
    tokens = mx.array([[1, 2, 3, 4], [1, 2, 5, 6]])
    logits, _ = model(tokens, last_only=False)
    last_logits, _ = model(tokens)

    assert bool(mx.allclose(logits[0, :2], logits[1, :2], atol=1e-5).item())
    assert bool(mx.allclose(last_logits, logits[:, -1:], atol=1e-5).item())


def test_decoder_matches_numpy_with_explicit_key_value_head_repetition():
    spec = ModelSpec(2, 64, 4, 2, 128, 32, tied_embeddings=False)
    tokens = np.array([[1, 2, 3, 4], [7, 4, 5, 6]], dtype=np.int32)
    mx.random.seed(0)
    with mx.stream(mx.cpu):
        model = Decoder(spec)
        logits, cache = model(mx.array(tokens), last_only=False)
        mx.eval(logits, cache)
    weights = dict((name, np.asarray(weight)) for name, weight in tree_flatten(model.parameters()))

    def norm(x, name):
        return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5) * weights[f"{name}.weight"]

    batch, length = tokens.shape
    positions = np.arange(length)
    causal = positions[:, None] >= positions[None, :]
    groups = spec.n_heads // spec.n_kv_heads
    gelu_erf = np.vectorize(erf, otypes=[np.float32])
    hidden = weights["emb.weight"][tokens]
    for layer, (key, value) in enumerate(cache):
        prefix = f"blocks.{layer}"
        x = norm(hidden, f"{prefix}.n1")
        q, k, v = (
            (x @ weights[f"{prefix}.{name}.weight"].T)
            .reshape(batch, length, heads, spec.head_dim).transpose(0, 2, 1, 3)
            for name, heads in (("q", spec.n_heads), ("k", spec.n_kv_heads), ("v", spec.n_kv_heads))
        )
        np.testing.assert_allclose(np.asarray(key), k, atol=1e-5)
        np.testing.assert_allclose(np.asarray(value), v, atol=1e-5)
        scores = q @ np.repeat(k, groups, axis=1).swapaxes(-1, -2) / sqrt(spec.head_dim)
        scores = np.where(causal, scores, -np.inf)
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        attended = probabilities @ np.repeat(v, groups, axis=1)
        attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, spec.d_model)
        hidden = hidden + attended @ weights[f"{prefix}.o.weight"].T
        up = norm(hidden, f"{prefix}.n2") @ weights[f"{prefix}.up.weight"].T
        gelu = up * 0.5 * (1 + gelu_erf(up / sqrt(2)))
        hidden = hidden + gelu @ weights[f"{prefix}.down.weight"].T

    expected = norm(hidden, "norm") @ weights["head.weight"].T
    np.testing.assert_allclose(np.asarray(logits), expected, atol=1e-5)
