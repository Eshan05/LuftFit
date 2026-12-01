"""Build small random BF16 checkpoints for the unmodified native Ollama runner."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mlx.core as mx
from mlx.utils import tree_flatten

CAPTURE = Path(__file__).resolve().parent.parent / "qwen3-plan" / "capture"
sys.path.insert(0, str(CAPTURE))
from fixtures import inspect
from run_native import OLLAMA, server


HIDDEN = 512
FFN = 1024
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 128
VOCAB = 8192
LAYERS = 4
EXPERTS = 4
MOE_FFN = 256
CONTEXT = 4096
FULL = "full_attention"
SLIDING = "sliding_attention"
ARCHITECTURES = {
    "llama": "LlamaForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_5": "Qwen3_5ForCausalLM",
    "qwen3_5_moe": "Qwen3_5MoeForCausalLM",
    "lfm3": "Lfm3ForCausalLM",
    "gemma4_text": "Gemma4ForCausalLM",
    "nemotron_h": "NemotronHForCausalLM",
    "glm4_moe_lite": "Glm4MoeLiteForCausalLM",
    "laguna": "LagunaForCausalLM",
    "cohere2_moe": "Cohere2MoeForCausalLM",
}


def config_for(name, vocab_size=VOCAB, intermediate_size=FFN):
    common = dict(
        model_type=name, architectures=[ARCHITECTURES[name]], hidden_size=HIDDEN,
        intermediate_size=intermediate_size, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, vocab_size=vocab_size,
        max_position_embeddings=CONTEXT, rms_norm_eps=1e-5, rope_theta=10000.0,
        tie_word_embeddings=True, torch_dtype="bfloat16", eos_token_id=256, bos_token_id=257,
    )
    if name in {"qwen3_5", "qwen3_5_moe"}:
        common.update(
            full_attention_interval=2, linear_num_value_heads=4, linear_num_key_heads=2,
            linear_key_head_dim=64, linear_value_head_dim=64, linear_conv_kernel_dim=4,
        )
        if name.endswith("_moe"):
            common.update(
                num_experts=EXPERTS, num_experts_per_tok=2, decoder_sparse_step=1,
                moe_intermediate_size=MOE_FFN, shared_expert_intermediate_size=MOE_FFN,
            )
    if name == "lfm3":
        common.update(layer_types=["conv", SLIDING, "conv", FULL], sliding_window=512,
                      norm_eps=1e-5, conv_L_cache=3, use_sandwich_norm=True,
                      rope_parameters={FULL: {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
                                       SLIDING: {"rope_theta": 10000.0}})
    if name == "gemma4_text":
        common.update(layer_types=[SLIDING, FULL, SLIDING, FULL], sliding_window=512,
                      num_kv_shared_layers=0, hidden_size_per_layer_input=32,
                      vocab_size_per_layer_input=vocab_size, use_double_wide_mlp=False,
                      global_head_dim=HEAD_DIM)
    if name == "nemotron_h":
        common.update(
            layers_block_type=["linear_attention", "mlp", FULL, "mlp"],
            attention_bias=False, mlp_bias=False, mamba_num_heads=8, mamba_head_dim=64,
            mamba_proj_bias=False, ssm_state_size=64, conv_kernel=4, n_groups=2,
            layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
        )
    if name == "glm4_moe_lite":
        common.update(
            tie_word_embeddings=False, kv_lora_rank=64, q_lora_rank=128, qk_nope_head_dim=64,
            qk_rope_head_dim=64, v_head_dim=128, num_key_value_heads=HEADS,
            moe_intermediate_size=MOE_FFN, n_routed_experts=EXPERTS, n_shared_experts=1,
            num_experts_per_tok=2, first_k_dense_replace=1, num_nextn_predict_layers=0,
        )
    if name == "laguna":
        common.update(
            layer_types=[SLIDING, FULL, SLIDING, FULL], sliding_window=512,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            num_attention_heads_per_layer=[HEADS, 2, HEADS, 2], num_experts=EXPERTS,
            num_experts_per_tok=2, moe_intermediate_size=MOE_FFN,
            shared_expert_intermediate_size=MOE_FFN,
        )
    if name == "cohere2_moe":
        common.update(
            layer_types=[SLIDING, FULL, SLIDING, FULL], sliding_window=512,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"], first_k_dense_replace=1,
            prefix_dense_intermediate_size=intermediate_size, num_experts=EXPERTS, num_experts_per_tok=2,
            num_shared_experts=1, moe_intermediate_size=MOE_FFN, layer_norm_eps=1e-5,
        )
    return common


def linear(weights, name, out_dim, in_dim):
    weights[name + ".weight"] = (out_dim, in_dim)


def mlp(weights, prefix, width):
    linear(weights, prefix + ".gate_proj", width, HIDDEN)
    linear(weights, prefix + ".up_proj", width, HIDDEN)
    linear(weights, prefix + ".down_proj", HIDDEN, width)


def attention(weights, prefix):
    linear(weights, prefix + ".q_proj", HEADS * HEAD_DIM, HIDDEN)
    linear(weights, prefix + ".k_proj", KV_HEADS * HEAD_DIM, HIDDEN)
    linear(weights, prefix + ".v_proj", KV_HEADS * HEAD_DIM, HIDDEN)
    linear(weights, prefix + ".o_proj", HIDDEN, HEADS * HEAD_DIM)


def manual_shapes(name, config):
    weights = {"model.embed_tokens.weight": (config["vocab_size"], HIDDEN)}
    ffn = config["intermediate_size"]
    if name == "lfm3":
        weights["model.embedding_norm.weight"] = (HIDDEN,)
    else:
        weights["model.norm.weight"] = (HIDDEN,)
    for layer, kind in enumerate(config["layer_types"]):
        prefix = f"model.layers.{layer}"
        if name == "lfm3":
            for norm in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
                weights[f"{prefix}.{norm}.weight"] = (HIDDEN,)
            linear(weights, prefix + ".feed_forward.w1", ffn, HIDDEN)
            linear(weights, prefix + ".feed_forward.w2", HIDDEN, ffn)
            linear(weights, prefix + ".feed_forward.w3", ffn, HIDDEN)
            if kind == "conv":
                linear(weights, prefix + ".conv.in_proj", 3 * HIDDEN, HIDDEN)
                linear(weights, prefix + ".conv.out_proj", HIDDEN, HIDDEN)
                weights[prefix + ".conv.conv.weight"] = (HIDDEN, 1, config["conv_L_cache"])
            else:
                attn = prefix + ".self_attn"
                attention(weights, attn)
                linear(weights, attn + ".gate_proj", HEADS, HIDDEN)
                weights[attn + ".q_norm.weight"] = (HEAD_DIM,)
                weights[attn + ".k_norm.weight"] = (HEAD_DIM,)
        else:
            weights[prefix + ".input_layernorm.weight"] = (HIDDEN,)
            attention(weights, prefix + ".self_attn")
            prefix += ".mlp"
            if layer == 0:
                mlp(weights, prefix, ffn)
            else:
                linear(weights, prefix + ".gate", EXPERTS, HIDDEN)
                weights[prefix + ".experts.gate_proj.weight"] = (EXPERTS, MOE_FFN, HIDDEN)
                weights[prefix + ".experts.up_proj.weight"] = (EXPERTS, MOE_FFN, HIDDEN)
                weights[prefix + ".experts.down_proj.weight"] = (EXPERTS, HIDDEN, MOE_FFN)
                mlp(weights, prefix + ".shared_experts", MOE_FFN)
    return weights


def make_weights(name, config, seed=1729):
    mx.random.seed(seed)
    if name in {"cohere2_moe", "lfm3"}:
        shapes = manual_shapes(name, config)
    else:
        module_name = {"qwen3_5_moe": "qwen3_5"}.get(name, name)
        module = import_module(f"mlx_lm.models.{module_name}")
        model = module.Model(module.ModelArgs.from_dict(config))
        shapes = {key: param.shape for key, param in tree_flatten(model.parameters())}
    weights = {}
    for key, shape in sorted(shapes.items()):
        native_key = key
        if name == "qwen3_5_moe":
            native_key = key.replace(".mlp.switch_mlp.", ".mlp.experts.")
        if name == "laguna":
            native_key = key.replace(".mlp.gate.proj.", ".mlp.gate.")
            native_key = native_key.replace(".mlp.gate.e_score_correction_bias",
                                            ".mlp.experts.e_score_correction_bias")
        if name == "glm4_moe_lite" and key.endswith(".self_attn.embed_q.weight"):
            prefix = key.removesuffix(".embed_q.weight")
            native_key = prefix + ".kv_b_proj.weight"
            shape = (HEADS * (config["qk_nope_head_dim"] + config["v_head_dim"]), config["kv_lora_rank"])
        if name == "glm4_moe_lite" and key.endswith(".self_attn.unembed_out.weight"):
            continue
        dtype = mx.float32 if key.endswith((".A_log", ".D", ".dt_bias", ".e_score_correction_bias")) else mx.bfloat16
        value = mx.random.normal(shape, dtype=dtype) * 0.015 if len(shape) > 1 else mx.ones(shape, dtype=dtype)
        mx.eval(value)
        weights[native_key] = value
    return weights


def create(name, directory, *, vocab_size=VOCAB, intermediate_size=FFN, seed=1729):
    root = directory / name
    folder = root / "checkpoint"
    folder.mkdir(parents=True)
    config = config_for(name, vocab_size, intermediate_size)
    config_path = folder / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    if name == "lfm3":
        (folder / "generation_config.json").write_text('{"eos_token_id": 256}\n')
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(CAPTURE / file, folder / file)
    weights = make_weights(name, config, seed)
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    modelfile = folder / "Modelfile"
    modelfile.write_text(f"FROM {folder}\n")
    store = root / "store"
    with server(store, root / "create.log") as (_, env):
        with (root / "import.log").open("x") as log:
            subprocess.run([OLLAMA, "create", name + ":latest", "-f", modelfile],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    record = inspect(store, config_path)
    (root / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, record["weight_bytes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", choices=ARCHITECTURES, nargs="+")
    parser.add_argument("--vocab-size", type=int, default=VOCAB)
    parser.add_argument("--intermediate-size", type=int, default=FFN)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.vocab_size < 258 or args.intermediate_size <= 0:
        parser.error("The fixture vocabulary must include all tokenizer IDs and the intermediate size must be positive")
    failures = {}
    for name in args.names:
        try:
            create(name, args.directory.resolve(), vocab_size=args.vocab_size,
                   intermediate_size=args.intermediate_size, seed=args.seed)
        except Exception as error:
            failures[name] = str(error)
            print(f"{name}: {type(error).__name__}: {error}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
