"""Run one cold native Ollama text request against a local synthetic checkpoint."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


REPEAT = "the quick brown fox jumps over the lazy dog. "
OLLAMA = shutil.which("ollama")
MLX_SHA = "bc505cec419a6ff5445e8dad6dbd59ba9ff89e0c438c39c7aeb387bf1ed3171f"
OLLAMA_SHA = "f88caf391454e235e14192c9ac08641ffa2044fc96fd37197ff72fac753f630b"
MLXC_SHA = "835b51254eddc2909921572eea1189cdc8c77db80dac29c3091276c74761c111"
OBSERVER_MODES = ("full", "allocator", "buffered", "buffered-sites", "buffered-caller", "buffered-boundary")


def homebrew_library(formula, file):
    prefix = subprocess.check_output(["brew", "--prefix", formula], text=True).strip()
    return Path(prefix) / "lib" / file


def api(base, path, data=None, timeout=5):
    payload = json.dumps(data).encode() if data is not None else None
    request = Request(base + path, payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def server(store, log_path, observer=None, *, observer_mode="full"):
    if not OLLAMA:
        raise RuntimeError("Install the pinned Ollama executable before collecting data")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    base = "http://" + address
    env = os.environ.copy()
    for key in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "DYLD_INSERT_LIBRARIES",
                "LUFTFIT_TRACE_PREFIX", "LUFTFIT_TRACE_BINDINGS", "LUFTFIT_MLXC_PATH",
                "LUFTFIT_ALLOCATOR_TRACE_MODE"):
        env.pop(key, None)
    env.update(OLLAMA_HOST=address, OLLAMA_MODELS=str(store.resolve()), OLLAMA_DEBUG="2",
               OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1", OLLAMA_NUM_PARALLEL="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_KV_CACHE_TYPE="f16")
    if observer:
        if observer_mode not in OBSERVER_MODES:
            raise ValueError(f"Unknown observer mode: {observer_mode}")
        mlx = homebrew_library("mlx", "libmlx.dylib")
        mlxc = homebrew_library("mlx-c", "libmlxc.dylib")
        for file, expected in ((mlx, MLX_SHA), (mlxc, MLXC_SHA), (Path(OLLAMA), OLLAMA_SHA)):
            with file.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != expected:
                    raise RuntimeError(f"Binary does not match the pinned observer ABI: {file.name}")
        libraries = [observer / "trace-allocator.dylib"]
        if observer_mode == "full":
            libraries.append(observer / "trace-bindings.dylib")
        if not all(path.is_file() for path in libraries):
            raise RuntimeError("Build the observer libraries before tracing")
        env.update(
            DYLD_INSERT_LIBRARIES=":".join(str(path.resolve()) for path in libraries),
            LUFTFIT_TRACE_PREFIX=str(log_path.with_suffix("").resolve()),
            LUFTFIT_ALLOCATOR_TRACE_MODE=observer_mode,
            LUFTFIT_MLXC_PATH=str(mlxc),
        )
        if observer_mode == "full":
            env["LUFTFIT_TRACE_BINDINGS"] = "1"
    with log_path.open("x") as log:
        process = subprocess.Popen([str(OLLAMA), "serve"], stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited during startup, see {log_path}")
                try:
                    if api(base, "/api/version", timeout=1)["version"] != "0.40.19":
                        raise RuntimeError("This experiment requires Ollama 0.40.19")
                    break
                except (URLError, TimeoutError):
                    sleep(0.1)
            else:
                raise RuntimeError(f"Server timed out, see {log_path}")
            yield base, env
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)


def run(prefix, store, model, tokens, context, observer, *, observer_mode="full"):
    log_path = prefix.with_suffix(".log")
    with server(store, log_path, observer, observer_mode=observer_mode) as (base, _):
        assert api(base, "/api/ps")["models"] == []
        assert model in {entry["name"] for entry in api(base, "/api/tags")["models"]}
        result = api(base, "/api/generate", {
            "model": model, "prompt": (REPEAT * (tokens // len(REPEAT) + 1))[:tokens],
            "raw": True, "stream": False, "keep_alive": "1m",
            "options": {"num_ctx": context, "num_predict": 1, "temperature": 0},
        }, timeout=120)
        assert result["prompt_eval_count"] == tokens, result["prompt_eval_count"]
        assert result["eval_count"] == 1 and not result.get("prompt_eval_cached_count")
        loaded, = api(base, "/api/ps")["models"]
        assert loaded["runner"] == "mlx" and loaded["context_length"] == context
    log = log_path.read_text()
    assert '"MLX version"=0.32.5' in log
    forwards = [line for line in log.splitlines() if 'msg="mlx prompt forward"' in line]
    assert len(forwards) > 0 and f"processed={tokens - 1} total={tokens} " in forwards[-1]
    pick = r'\bmemory\.(active|cache|peak)="([\d.]+) ([GMK]?i?B)"'
    output = {
        "tokens": tokens, "context": context, "runtime": "Ollama 0.40.19 / MLX 0.32.5",
        "tracing": observer is not None, "prefill_seconds": result["prompt_eval_duration"] / 1e9,
        "prefill": [{
            "timestamp": line.split()[0].removeprefix("time="),
            "processed": int(re.search(r"\bprocessed=(\d+)", line)[1]),
            **{kind: {"value": float(amount), "unit": unit} for kind, amount, unit in re.findall(pick, line)},
        } for line in forwards],
    }
    if observer and observer_mode != "full":
        output["observer_mode"] = observer_mode
    prefix.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n")
    print(prefix.name, tokens, output["prefill"][-1]["peak"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("tokens", type=int)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--observer-dir", type=Path, help="Optional directory containing the pinned trace libraries")
    parser.add_argument("--observer-mode", choices=OBSERVER_MODES, default="full")
    args = parser.parse_args()
    run(args.prefix, args.store, args.model, args.tokens, args.context, args.observer_dir,
        observer_mode=args.observer_mode)


if __name__ == "__main__":
    main()
