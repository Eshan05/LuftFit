"""Recreate the Granite forecast from the archived checkpoint headers."""

import argparse
from datetime import datetime, timezone
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

from luftfit.mlx_kv import KVLayout, cache_capacity_after_update, estimate as kv_estimate
from luftfit.mlx_prefill import local_attention_graph

HERE = Path(__file__).resolve().parent
METADATA = HERE / "metadata"
GIB = 1 << 30
OUTPUT = 512
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
SHARDS = {
    "BF16": "granite-4.2-8b",
    "Q4 MLX": "granite-4.2-8b-q4-mlx",
    "Q8 MLX": "granite-4.2-8b-q8-mlx",
    "NVFP4": "granite-4.2-8b-nvfp4",
}


def read_metadata(name):
    return json.loads((METADATA / f"{name}.metadata.json").read_bytes())


def shard(checkpoint_name, entry):
    name = entry["name"]
    raw = (METADATA / f"{checkpoint_name}--{name}.header.json").read_bytes()
    size = len(raw)
    if not 0 < size <= 8 << 20:
        raise ValueError(f"Unexpected header size for {name}")
    tensors = json.loads(raw)
    offsets = [tensor["data_offsets"] for key, tensor in tensors.items() if key != "__metadata__"]
    nbytes = sum(end - start for start, end in offsets)
    if nbytes != entry["file_bytes"] - size - 8:
        raise ValueError(f"Tensor payload differs from the file length for {name}")
    return {"name": name, "payload_bytes": nbytes, "header_bytes_read": size + 8,
            "header_sha256": sha256(raw).hexdigest()}


def checkpoint(item):
    variant,name=item
    data=read_metadata(name)
    rows=[entry for entry in data["tensors"] if entry["name"].endswith(".safetensors")]
    pieces = [shard(name, row) for row in rows]
    return variant,{"repo":data["id"],"revision":data["sha"],"weights_bytes":sum(s["payload_bytes"] for s in pieces),
                    "metadata_bytes_read":sum(s["header_bytes_read"] for s in pieces),"headers":pieces}


@cache
def attention_path(heads, kv_heads, dim, queries, keys):
    return local_attention_graph([1,heads,queries,keys], kv_heads, dim, "bfloat16")["path"]


def prefill(config, layout, context, step, bits):
    """Account for one cache replacement and the largest operator live during a cold chunk."""
    prompt=context-OUTPUT
    heads,kv,dim,layers=layout.query_heads,layout.kv_heads,layout.head_dim,layout.layers
    plain=4*kv*dim
    packed=2*kv*(dim*bits//8+4*(dim//64)) if bits else plain
    # Same storage schedule as MLX-LM generate_step, including the BF16
    # cache built before the default quantization threshold is crossed.
    cache=kv_estimate(config,prompt=prompt,output=OUTPUT,bits=bits or 4,group_size=64,
                      quantized_kv_start=5000 if bits else context+1,prefill_step=step)
    cap=0
    offset=0
    quantized=False
    modeled=score_floor=score_peak=0
    paths=set()
    while offset<prompt:
        queries=min(step,prompt-1-offset) if offset<prompt-1 else 1
        end=offset+queries
        new=cache_capacity_after_update(cap,offset,queries)
        row=packed if quantized else plain
        path="materialized" if quantized else attention_path(heads,kv,dim,queries,end)
        if path=="unknown":
            raise RuntimeError("Unresolved native attention graph")
        paths.add(path)
        score=2*heads*queries*end if path=="materialized" else 0
        score_peak=max(score_peak,score)
        # The penultimate layer is the last whose operator output feeds a
        # prefill cache write. A final single-token seed evaluates all layers.
        operator_cache=row*(layers*new-(new-cap if queries>1 else 0))
        score_floor=max(score_floor, operator_cache+score, layers*row*new)
        hidden=2*queries*config["hidden_size"]
        intermediate=2*queries*config["intermediate_size"]
        # Per-layer replacement temporarily reads old KV and writes the new
        # storage, including the zero extension. This release policy also
        # allows the fused gate and residual tensors to share backing buffers.
        replacement=(cap*row+(new-cap)*row if 0<cap<new else 0)
        cache_update=layers*row*new+replacement+hidden+plain*queries
        # Track one layer's SwiGLU projections and residuals or SDPA output
        # and score. Do not assume the two operators peak at the same instant.
        operator=operator_cache+max(2*intermediate+3*hidden, score+3*hidden)
        modeled=max(modeled,cache_update,operator)
        if bits and not quantized and end>=5000:
            # During layer-by-layer conversion one float and packed cache
            # can coexist. Overlap across several conversions stays open.
            modeled=max(modeled,layers*new*plain+new*packed)
            quantized=True
        cap,offset=new,end
    return {"decoding_end_kv_bytes":cache["decode"]["full_attention_kv_bytes"],"bf16_per_token_bytes":plain*layers,
            "packed_per_token_bytes":packed*layers,"prefill_increment_scenario_bytes":modeled,
            "prefill_single_score_floor_increment_bytes":score_floor,"largest_score_bytes":score_peak,
            "attention_paths":sorted(paths),"cache_conversion":cache["conversion"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New destination for the recreated forecast JSON")
    args = parser.parse_args()
    cfg=read_metadata(SHARDS["BF16"])["config"]
    layout=KVLayout.from_config(cfg)
    weights = dict(map(checkpoint, SHARDS.items()))
    fields=("hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","intermediate_size",
            "max_position_embeddings","tie_word_embeddings")
    for name in SHARDS.values():
        metadata=read_metadata(name)["config"]
        assert all(metadata[key]==cfg[key] for key in fields)
    gg=read_metadata("granite-4.2-8b-GGUF")
    gguf={v["name"].removeprefix("granite-4.2-8b-").removesuffix(".gguf"):v["file_bytes"]
          for v in gg["tensors"]}
    cases={}
    for context in CONTEXTS:
        timings={f"{bits or 'bf16'}-step{step}":prefill(cfg,layout,context,step,bits)
                 for bits,step in [(None,2048),(None,512),(4,2048),(4,512),(8,2048),(8,512)]}
        cases[str(context)]=timings
    def budget_limits(weights, row_bytes, budget):
        # The best-case storage ceiling ignores workspace and rounds the
        # token capacity down to an MLX 256-token allocation boundary.
        remaining=budget*GIB-weights
        total=min(cfg["max_position_embeddings"],max(0,remaining//(row_bytes*256)*256))
        return max(0,total-OUTPUT)
    floor_bounds={}
    q4=weights["Q4 MLX"]["weights_bytes"]
    for budget in (2,6,8,12,16,20,24,28):
        floor_bounds[str(budget)]={mode:budget_limits(q4,case["packed_per_token_bytes"],budget)
                             for mode,case in cases["131072"].items() if mode.endswith("-step2048")}
    result={"frozen_at_utc":datetime.now(timezone.utc).isoformat(),"scope":
            "Prediction frozen before searching for real-use reports. One cold MLX-LM 0.32.2 text request, MLX 0.32.5 Metal, BF16 activations; total context includes 512 output tokens. Per-layer release and one attention score are limited analytical scenarios. Process peak, paging, p95 timing and memory cannot be derived from this metadata.",
            "config":cfg,"kv_geometry":vars(layout),"output_tokens_reserved":OUTPUT,
            "weights":weights,"gguf_revision":gg["sha"],"gguf_file_bytes":gguf,
            "cases":cases,"q4_mlx_prompt_storage_ceilings":floor_bounds}
    with args.output.open("x") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
    print("FROZEN",result["frozen_at_utc"],"weights",{v:round(c["weights_bytes"]/GIB,3) for v,c in weights.items()})
    for length,row in cases.items():
        bf16=row["bf16-step2048"]
        print(length,"Q4+BF16 floor/phase",round((q4+bf16["decoding_end_kv_bytes"])/GIB,3),
              round((q4+bf16["prefill_increment_scenario_bytes"])/GIB,3),
              "Q4 KV step2048/512",*[round((q4+row[name]["prefill_increment_scenario_bytes"])/GIB,3)
                                     for name in ("4-step2048","4-step512")],flush=True)


if __name__=="__main__":
    main()
