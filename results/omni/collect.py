"""Measure cold, text-only Ollama requests with process sampling."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
from threading import Event, Thread
from time import monotonic, sleep, time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from luftfit.macos_memory import MacMemory

MANIFEST = Path("manifests/registry.ollama.ai/library/lfm3-omni/latest")

def api(base, path, payload=None, timeout=5):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)

def descendants(parent):
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,comm="], text=True)
    pending = [parent]
    children = []
    for root in pending:
        for line in rows.splitlines():
            pid, ppid, name = line.split(None, 2)
            if int(ppid) == root:
                pending.append(int(pid))
                children.append((int(pid), Path(name).name))
    return children

def measure(plan, case, trial, *, forecast_dir, output, model_root, executable):
    context = case["context"]
    name = f"{context}-run{trial}"
    prompt = (forecast_dir / case["prompt_file"]).read_bytes()
    assert sha256(prompt).hexdigest() == case["prompt_sha256"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    address = f"127.0.0.1:{port}"
    base = f"http://{address}"
    env = os.environ | {
        "OLLAMA_HOST": address, "OLLAMA_MODELS": str(model_root),
        "OLLAMA_NO_CLOUD": "1", "OLLAMA_NOPRUNE": "1",
        "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_DEBUG": "2", "OLLAMA_KV_CACHE_TYPE": "f16",
    }
    for key in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "DYLD_INSERT_LIBRARIES"):
        env.pop(key, None)
    with (output / f"{name}.log").open("x") as log:
        server = subprocess.Popen([executable, "serve"], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        stopped = Event()
        worker = None
        samples = []
        memory = MacMemory()
        failures = []
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited. Read {name}.log")
                try:
                    version = api(base, "/api/version", timeout=1)["version"]
                    break
                except (URLError, TimeoutError):
                    sleep(.1)
            else:
                raise RuntimeError("Temporary Ollama server did not start")
            assert version == plan["ollama"]
            assert not api(base, "/api/ps")["models"]
            tagged = api(base, "/api/tags")["models"]
            entry = next(m for m in tagged if m["name"] == plan["model"])
            manifest_path = model_root / MANIFEST
            manifest_bytes = manifest_path.read_bytes()
            assert sha256(manifest_bytes).hexdigest() == plan["manifest_sha256"]
            inner_digests = {
                layer["digest"].removeprefix("sha256:") for layer in json.loads(manifest_bytes)["layers"]
                if layer["mediaType"] == "application/vnd.docker.distribution.manifest.v2+json"
            }
            assert entry["digest"].removeprefix("sha256:") in {plan["manifest_sha256"], *inner_digests}, entry
            started = monotonic()

            def sample():
                critical_since = None
                try:
                    while not stopped.is_set():
                        pids = [(server.pid, "server"), *descendants(server.pid)]
                        pressure = memory.pressure()
                        row = {"seconds": monotonic() - started, "epoch": time(), "pressure": pressure,
                               "processes": {}}
                        for pid, label in pids:
                            memory._pid = pid
                            try:
                                footprint, high = memory.process()
                            except OSError:
                                continue
                            row["processes"][str(pid)] = {
                                "label": label, "footprint_bytes": footprint,
                                "lifetime_high_water_bytes": high,
                            }
                        samples.append(row)
                        critical_since = (critical_since or monotonic()) if pressure == 4 else None
                        if (sum(item["footprint_bytes"] for item in row["processes"].values()) > 9 * 2**30
                                or (critical_since is not None and monotonic() - critical_since > 2)):
                            failures.append("Stopped at the 9 GiB process-tree or sustained critical-pressure guard")
                            os.killpg(server.pid, signal.SIGTERM)
                            return
                        stopped.wait(.08)
                except Exception as error:
                    failures.append(str(error))

            paging_before = asdict(memory.paging())
            worker = Thread(target=sample, daemon=True)
            worker.start()
            result = api(base, "/api/generate", {
                "model": plan["model"], "prompt": prompt.decode(), "raw": True,
                "stream": False, "keep_alive": "2m",
                "options": {"num_ctx": context, "num_predict": case["max_output_tokens"], "temperature": 0},
            }, timeout=600)
            loaded = api(base, "/api/ps")["models"]
            sleep(.25)
            stopped.set()
            worker.join()
            assert not failures, failures
            assert result["done"] and result["prompt_eval_count"] == case["input_tokens"], result
            assert not result.get("prompt_eval_cached_count"), result
            assert len(loaded) == 1 and loaded[0]["context_length"] == context and loaded[0]["runner"] == "mlx", loaded
            paging_after = asdict(memory.paging())
            report = {
                "trial": trial, "version": version, "result": result, "case": case, "ollama_ps_after": loaded,
                "runner_samples": samples,
                "paging_delta_pages": {k: paging_after[k] - paging_before[k] for k in paging_after},
            }
            with (output / f"{name}.json").open("x") as f:
                json.dump(report, f, indent=2)
            print(name, result["prompt_eval_count"], result.get("eval_count"), json.dumps(loaded), flush=True)
            api(base, "/api/generate", {"model": plan["model"], "keep_alive": 0}, timeout=10)
        except (HTTPError, OSError, RuntimeError, AssertionError) as error:
            (output / f"{name}-failure.json").write_text(json.dumps({
                "error": repr(error), "guard": failures, "runner_samples": samples,
            }, indent=2) + "\n")
            if not isinstance(error, HTTPError):
                raise
            raise RuntimeError(f"Ollama HTTP {error.code}: {error.read().decode()}") from error
        finally:
            stopped.set()
            if worker is not None:
                worker.join(timeout=2)
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=5)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contexts", nargs="+", type=int)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path,
                        default=Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models")))
    parser.add_argument("--ollama", default="ollama", help="Ollama 0.40.19 executable")
    args = parser.parse_args()
    if args.trial < 1:
        parser.error("--trial must be positive")
    frozen = args.forecast.resolve()
    plan = json.loads(frozen.read_bytes())
    model_root = args.models_dir.expanduser().resolve()
    manifest = model_root / MANIFEST
    if not manifest.is_file() or sha256(manifest.read_bytes()).hexdigest() != plan["manifest_sha256"]:
        parser.error("The local Omni manifest does not match the frozen checkpoint")
    cases = {case["context"]: case for case in plan["cases"]}
    if unknown := set(args.contexts) - cases.keys():
        parser.error(f"No frozen forecast for contexts {sorted(unknown)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        measure(plan, cases[context], args.trial, forecast_dir=frozen.parent,
                output=args.output, model_root=model_root, executable=args.ollama)


if __name__ == "__main__":
    main()
