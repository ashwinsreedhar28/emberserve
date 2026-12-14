"""Runpod Serverless worker entry point: start `emberserve serve`, wait for it, then serve jobs.

Environment (all optional): MODEL_DIR (a snapshot baked into the image; default /models/model),
MODEL_REPO (fetch at cold start instead, streamed into the engine as it arrives: fetch.py;
MODEL_REVISION, DOWNLOAD_WORKERS (8), WEIGHTS_TIMEOUT (900 s), WEIGHTS_STREAM=0 to download
everything before starting), DTYPE (float16), ATTN_BACKEND (paged_flash),
BLOCK_SIZE (256), MAX_MODEL_LEN (4096), MAX_NUM_SEQS (256), CUDA_GRAPHS (1), PREFIX_CACHING (0),
AGENT_MODE (0; when 1, defaults PREFIX_CACHING=1, ENABLE_DAG_EVICTION=1, HOST_KV_DTYPE=fp8,
HOST_KV_GB=auto), NUM_HOST_BLOCKS, HOST_KV_GB, HOST_KV_DTYPE, LAYER_PIPELINED_PREFETCH,
ENABLE_DAG_EVICTION, STEERING_PROFILES, QUANTIZATION (unset | int8), TENSOR_PARALLEL_SIZE (1),
SERVED_MODEL_NAME (the model dir), EXTRA_SERVE_ARGS (appended verbatim), EMBERSERVE_PORT (8000),
MAX_CONCURRENCY (jobs per worker, 64), STARTUP_TIMEOUT (600 s), STREAM_FLUSH_MS (100; see
handler.py). Chunked prefill, piecewise graphs, async scheduling and the engine-core process
follow the CLI's CUDA defaults (README, "Run it"). RUNPOD_LB=1 turns the image into a
load-balancing worker: `emberserve serve` runs on 0.0.0.0:$PORT with no job wrapper (set PORT
and PORT_HEALTH on the endpoint).
"""

from __future__ import annotations

import os
import resource
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline  # noqa: E402

timeline.record_process_starts()

import httpx  # noqa: E402

from handler import make_handler  # noqa: E402

PORT = int(os.environ.get("EMBERSERVE_PORT", "8000"))  # the proxy's local server (queue mode)
BASE_URL = f"http://127.0.0.1:{PORT}"
GIB = 1 << 30
CGROUP_UNLIMITED_FLOOR = 1 << 50  # >= 1 PiB in cgroup v1/v2 indicates no memory limit


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _is_truthy(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def _sysconf_phys_bytes() -> int:
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page_sz > 0:
            return pages * page_sz
    except (AttributeError, OSError, ValueError):
        pass
    return 16 * GIB


def _parse_meminfo_bytes(meminfo_file: Path) -> tuple[int, int] | None:
    if not meminfo_file.is_file():
        return None
    vals_kib: dict[str, int] = {}
    try:
        for line in meminfo_file.read_text().splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                vals_kib[key.strip()] = int(parts[0])
    except OSError:
        return None
    total_kib = vals_kib.get("MemTotal", 0)
    if total_kib <= 0:
        return None
    avail_kib = vals_kib.get("MemAvailable", vals_kib.get("MemFree", int(0.75 * total_kib)))
    return total_kib * 1024, max(0, avail_kib * 1024)


def detect_host_ram_budget_bytes(
    *,
    cgroup_max_path: str | os.PathLike = "/sys/fs/cgroup/memory.max",
    cgroup_cur_path: str | os.PathLike = "/sys/fs/cgroup/memory.current",
    meminfo_path: str | os.PathLike = "/proc/meminfo",
    check_memlock: bool = True,
) -> dict[str, int | bool]:
    """Inspect cgroup v2 memory limits, `/proc/meminfo`, and `RLIMIT_MEMLOCK` for L2 sizing."""
    cgroup_limited = False
    cgroup_limit = 0
    max_file = Path(cgroup_max_path)
    if max_file.is_file():
        try:
            raw_max = max_file.read_text().strip()
            if raw_max and raw_max != "max":
                parsed_max = int(raw_max)
                if 0 < parsed_max < CGROUP_UNLIMITED_FLOOR:
                    cgroup_limited = True
                    cgroup_limit = parsed_max
        except (OSError, ValueError):
            pass

    used_bytes = 0
    cur_file = Path(cgroup_cur_path)
    if cur_file.is_file():
        try:
            raw_cur = cur_file.read_text().strip()
            if raw_cur:
                used_bytes = max(0, int(raw_cur))
        except (OSError, ValueError):
            used_bytes = 0

    meminfo_pair = _parse_meminfo_bytes(Path(meminfo_path))
    if meminfo_pair is not None:
        host_total, host_avail = meminfo_pair
        if cgroup_limited:
            limit_bytes = min(cgroup_limit, host_total)
            available_container_bytes = min(max(0, limit_bytes - used_bytes), host_avail)
        else:
            limit_bytes = host_total
            available_container_bytes = host_avail
    elif cgroup_limited:
        limit_bytes = cgroup_limit
        available_container_bytes = max(0, cgroup_limit - used_bytes)
    else:
        limit_bytes = _sysconf_phys_bytes()
        available_container_bytes = max(0, int(0.75 * limit_bytes) - used_bytes)

    reserve_bytes = max(6 * GIB, int(0.30 * limit_bytes))
    usable_l2_bytes = max(0, available_container_bytes - reserve_bytes)

    memlock_unlimited = True
    memlock_bytes = CGROUP_UNLIMITED_FLOOR
    if check_memlock:
        try:
            soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            if soft != resource.RLIM_INFINITY and 0 <= soft < CGROUP_UNLIMITED_FLOOR:
                memlock_unlimited = False
                memlock_bytes = int(soft)
        except (AttributeError, OSError, ValueError):
            pass

    return {
        "limit_bytes": int(limit_bytes),
        "used_bytes": int(used_bytes),
        "available_container_bytes": int(available_container_bytes),
        "reserve_bytes": int(reserve_bytes),
        "usable_l2_bytes": int(usable_l2_bytes),
        "cgroup_limited": bool(cgroup_limited),
        "memlock_bytes": int(memlock_bytes),
        "memlock_unlimited": bool(memlock_unlimited),
    }


def _host_kv_bytes_per_block(
    cfg,
    *,
    dtype_str: str,
    block_size: int,
    host_kv_dtype: str,
) -> int:
    """Exact byte footprint of one L2 HostKVCache block across all decoder layers."""
    l1_key = dtype_str.strip().lower()
    l1_elem = {"float16": 2, "fp16": 2, "bfloat16": 2, "bf16": 2, "float32": 4, "fp32": 4}[l1_key]
    h_key = host_kv_dtype.strip().lower()
    if h_key in ("auto", "same", ""):
        storage_elem, is_fp8 = l1_elem, False
    elif h_key in ("fp16", "float16", "bf16", "bfloat16"):
        storage_elem, is_fp8 = 2, False
    elif h_key in ("fp32", "float32"):
        storage_elem, is_fp8 = 4, False
    elif h_key in ("fp8", "fp8_e4m3", "float8_e4m3fn"):
        storage_elem, is_fp8 = 1, True
    else:
        raise ValueError(f"unsupported host_kv_dtype {host_kv_dtype!r}")

    meta_elem = 2  # HostKVCache stores fp16/bf16 means and scales (2 bytes/element)
    per_channel_key_scale = block_size >= 8
    n_layers = int(cfg.num_hidden_layers)

    if cfg.mla is not None:
        d_lat = int(cfg.mla.latent_dim)
        payload = block_size * d_lat * storage_elem
        if not is_fp8:
            return n_layers * payload
        mean_b = d_lat * meta_elem
        scale_b = (d_lat if per_channel_key_scale else block_size) * meta_elem
        return n_layers * (payload + mean_b + scale_b)

    kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    hd = kv_heads * head_dim
    payload = 2 * block_size * hd * storage_elem
    if not is_fp8:
        return n_layers * payload
    k_mean_b = hd * meta_elem
    k_scale_b = (hd if per_channel_key_scale else (block_size * kv_heads)) * meta_elem
    v_scale_b = block_size * kv_heads * meta_elem
    return n_layers * (payload + k_mean_b + k_scale_b + v_scale_b)


def compute_host_kv_blocks(
    model_dir: str | os.PathLike,
    *,
    dtype_str: str = "float16",
    block_size: int = 256,
    host_kv_dtype: str = "fp8",
    host_kv_gb: str | float | None = "auto",
    max_auto_gb: float = 24.0,
    cgroup_max_path: str | os.PathLike = "/sys/fs/cgroup/memory.max",
    cgroup_cur_path: str | os.PathLike = "/sys/fs/cgroup/memory.current",
    meminfo_path: str | os.PathLike = "/proc/meminfo",
    check_memlock: bool = True,
) -> int:
    """Convert `HOST_KV_GB` (`'auto'` or explicit GiB) into an exact `--num-host-blocks` count."""
    if host_kv_gb is None or block_size <= 0:
        return 0
    raw = str(host_kv_gb).strip().lower() if isinstance(host_kv_gb, str) else host_kv_gb
    if raw == "" or raw == "none":
        return 0

    cfg_file = Path(model_dir) / "config.json"
    if not cfg_file.is_file():
        return 0

    use_defaults = (
        str(cgroup_max_path) == "/sys/fs/cgroup/memory.max"
        and str(cgroup_cur_path) == "/sys/fs/cgroup/memory.current"
        and str(meminfo_path) == "/proc/meminfo"
        and check_memlock is True
    )
    info = (
        detect_host_ram_budget_bytes()
        if use_defaults
        else detect_host_ram_budget_bytes(
            cgroup_max_path=cgroup_max_path,
            cgroup_cur_path=cgroup_cur_path,
            meminfo_path=meminfo_path,
            check_memlock=check_memlock,
        )
    )

    if raw == "auto":
        limit_b = int(info["limit_bytes"])
        avail_b = int(info["available_container_bytes"])
        reserve_b = max(6 * GIB, int(0.30 * limit_b))
        target_bytes = min(int(float(max_auto_gb) * GIB), max(0, avail_b - reserve_b))
    else:
        gb_val = float(raw)
        if gb_val <= 0.0:
            return 0
        target_bytes = int(gb_val * GIB)

    if target_bytes <= 0:
        return 0

    from emberserve.config import ModelConfig

    cfg = ModelConfig.from_hf_dir(model_dir)
    per_block = _host_kv_bytes_per_block(
        cfg,
        dtype_str=dtype_str,
        block_size=block_size,
        host_kv_dtype=host_kv_dtype,
    )
    if per_block <= 0:
        return 0

    num_blocks = target_bytes // per_block
    actual_bytes = num_blocks * per_block
    if (
        actual_bytes > 0
        and not bool(info.get("memlock_unlimited", True))
        and actual_bytes > int(info["memlock_bytes"])
    ):
        print(
            f"[worker] note: host L2 allocation ({actual_bytes / GIB:.2f} GiB, {num_blocks} blocks) "
            f"exceeds RLIMIT_MEMLOCK ({int(info['memlock_bytes']) / (1024 ** 2):.1f} MiB); "
            "HostKVCache will fall back to pageable host DRAM if pinning is refused",
            file=sys.stderr,
            flush=True,
        )
    return int(num_blocks)


def snapshot_complete(model_dir: str | os.PathLike) -> bool:
    """A whole checkpoint is there: config.json plus every weight file the safetensors index
    names (or model.safetensors). config.json alone is not enough: the fetcher writes it
    first, so a directory left by an interrupted download has it and no shards."""
    d = Path(model_dir)
    if not (d / "config.json").exists():
        return False
    index = d / "model.safetensors.index.json"
    if index.exists():
        import json

        names = set(json.loads(index.read_text())["weight_map"].values())
        return all((d / n).exists() for n in names)
    return (d / "model.safetensors").exists()


def effective_tp_size() -> int:
    """The tensor-parallel size the server will actually run with: the serve command this
    worker launches (TENSOR_PARALLEL_SIZE, then EXTRA_SERVE_ARGS) parsed by emberserve's own
    CLI parser, so abbreviations (`--tensor-parallel 2`) and `=` forms count exactly as
    `serve` counts them. The parser imports nothing heavy."""
    from emberserve.cli import build_parser

    cmd = serve_command("/models/model", _probe_only=True)
    try:
        args, _ = build_parser().parse_known_args(cmd[cmd.index("emberserve.cli") + 1:])
        return int(args.tensor_parallel_size)
    except (SystemExit, ValueError, AttributeError):  # malformed args: serve will fail too
        return int(env("TENSOR_PARALLEL_SIZE", "1") or 1)


def resolve_model_dir() -> str:
    """The snapshot to serve: baked into the image, or fetched at cold start.

    Fetched (MODEL_REPO set and nothing baked in): the small files are downloaded now and
    the shards in the background (fetch.py), and the server is told to wait for them
    (EMBERSERVE_WAIT_WEIGHTS_S), so the engine starts while the weights are still arriving.
    WEIGHTS_STREAM=0 downloads everything first instead."""
    model_dir = env("MODEL_DIR", "/models/model")
    repo = os.environ.get("MODEL_REPO")
    if not repo or snapshot_complete(model_dir):
        return model_dir
    revision = os.environ.get("MODEL_REVISION") or None
    # Only the streaming loader on one rank can wait for shards still downloading; tensor
    # parallelism and the reference loader read the files present, so they download first.
    streaming = (env("WEIGHTS_STREAM", "1") == "1" and effective_tp_size() == 1
                 and os.environ.get("EMBERSERVE_LOADER", "stream") != "safetensors")
    if not streaming:
        from huggingface_hub import snapshot_download

        snapshot_download(repo, local_dir=model_dir, revision=revision,
                          allow_patterns=["*.safetensors", "*.json", "merges.txt", "vocab.json",
                                          "*.txt", "*.py", "*.model", "*.tiktoken"])
        timeline.mark("weights_downloaded")
        return model_dir
    from fetch import Fetcher

    fetcher = Fetcher(repo, model_dir, revision=revision, workers=int(env("DOWNLOAD_WORKERS", "8")))
    shards = fetcher.fetch_small()
    fetcher.start_shards(shards)
    global FETCHER
    FETCHER = fetcher
    os.environ.setdefault("EMBERSERVE_WAIT_WEIGHTS_S", env("WEIGHTS_TIMEOUT", "900"))
    print(f"[worker] fetching {len(shards)} shards of {repo} in the background; the engine starts now",
          flush=True)
    return model_dir


def serve_command(
    model_dir: str,
    host: str = "127.0.0.1",
    port: int = PORT,
    *,
    _probe_only: bool = False,
) -> list[str]:
    agent_mode = _is_truthy(env("AGENT_MODE", "0"))
    dtype_str = env("DTYPE", "float16")
    block_size_str = env("BLOCK_SIZE", "256")
    cmd = [sys.executable, "-m", "emberserve.cli", "serve", "--model", model_dir,
           "--device", "cuda", "--dtype", dtype_str,
           "--attn-backend", env("ATTN_BACKEND", "paged_flash"),
           "--block-size", block_size_str,
           "--max-model-len", env("MAX_MODEL_LEN", "4096"),
           "--max-num-seqs", env("MAX_NUM_SEQS", "256"),
           "--host", host, "--port", str(port),
           "--served-model-name", env("SERVED_MODEL_NAME", model_dir)]
    if env("CUDA_GRAPHS", "1") == "1":
        cmd.append("--enable-cuda-graphs")
    if _is_truthy(env("PREFIX_CACHING", "1" if agent_mode else "0")):
        cmd.append("--enable-prefix-caching")

    host_kv_dtype = env("HOST_KV_DTYPE", "fp8" if agent_mode else "").strip()
    host_kv_gb = env("HOST_KV_GB", "auto" if agent_mode else "").strip()
    raw_num_host = os.environ.get("NUM_HOST_BLOCKS", "").strip()
    num_host_blocks = 0
    if raw_num_host:
        num_host_blocks = max(0, int(raw_num_host))
    elif host_kv_gb and not _probe_only:
        num_host_blocks = compute_host_kv_blocks(
            model_dir,
            dtype_str=dtype_str,
            block_size=int(block_size_str),
            host_kv_dtype=host_kv_dtype or "auto",
            host_kv_gb=host_kv_gb,
        )
    if num_host_blocks > 0:
        cmd += ["--num-host-blocks", str(num_host_blocks)]
    if host_kv_dtype and (host_kv_dtype.lower() != "auto" or num_host_blocks > 0):
        cmd += ["--host-kv-dtype", host_kv_dtype.lower()]

    raw_prefetch = os.environ.get("LAYER_PIPELINED_PREFETCH", "").strip()
    if raw_prefetch:
        cmd += ["--layer-pipelined-prefetch", raw_prefetch.lower()]

    if _is_truthy(env("ENABLE_DAG_EVICTION", "1" if agent_mode else "0")):
        cmd.append("--enable-dag-eviction")

    steering_profiles = os.environ.get("STEERING_PROFILES", "").strip()
    if steering_profiles and not _probe_only:
        if Path(steering_profiles).is_file():
            cmd += ["--steering-profiles", steering_profiles]
        else:
            print(
                f"[worker] warning: STEERING_PROFILES={steering_profiles} not found, "
                "starting without steering profiles",
                file=sys.stderr,
                flush=True,
            )

    if os.environ.get("QUANTIZATION"):
        cmd += ["--quantization", os.environ["QUANTIZATION"]]
    if env("TENSOR_PARALLEL_SIZE", "1") != "1":
        cmd += ["--tensor-parallel-size", env("TENSOR_PARALLEL_SIZE", "1")]
    cmd += shlex.split(env("EXTRA_SERVE_ARGS", ""))
    return cmd


def spawn_serve(cmd: list[str]) -> subprocess.Popen:
    """Start the server with its output relayed line by line to ours (the worker log), noting
    when the engine core prints its `[boot]` line."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    timeline.mark("serve_spawned")

    def relay() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            if "[boot]" in line:
                timeline.mark("engine_boot")
                timeline.note("engine_boot", line.strip())
            sys.stdout.write(line)
            sys.stdout.flush()

    threading.Thread(target=relay, name="serve-log", daemon=True).start()
    return proc


def _import_sdk(box: dict) -> None:
    import runpod

    box["runpod"] = runpod


FETCHER = None  # the background weight download, when MODEL_REPO is fetched at start


def wait_for_server(proc: subprocess.Popen, timeout_s: float, base_url: str = BASE_URL) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"emberserve serve exited with code {proc.returncode} during startup")
        if FETCHER is not None and FETCHER.error is not None:
            proc.kill()  # the engine would wait for shards that will never arrive
            raise SystemExit(f"weight download failed: {FETCHER.error}")
        try:
            if httpx.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit(f"emberserve serve did not become healthy within {timeout_s:.0f} s")


def main() -> None:
    timeline.mark("worker_main")
    model_dir = resolve_model_dir()
    if env("RUNPOD_LB", "0") == "1":
        # Load-balancing endpoint: Runpod routes HTTP straight to this container's $PORT and
        # polls /ping, so the server itself is the worker (no job wrapper, no SDK; streaming
        # is the server's own SSE). Set PORT and PORT_HEALTH on the endpoint to the same value.
        # This process stays as a supervisor so the log carries the start-to-healthy time.
        port = int(env("PORT", "8000"))
        cmd = serve_command(model_dir, host="0.0.0.0", port=port)
        print("[worker] load-balancing mode: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        t0 = time.monotonic()
        proc = spawn_serve(cmd)
        wait_for_server(proc, float(env("STARTUP_TIMEOUT", "600")), f"http://127.0.0.1:{port}")
        timeline.mark("serve_healthy")
        print(f"[worker] emberserve up in {time.monotonic() - t0:.1f} s (load-balancing mode)", flush=True)
        sys.exit(proc.wait())
    cmd = serve_command(model_dir)
    print("[worker] starting: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    t0 = time.monotonic()
    proc = spawn_serve(cmd)
    # the SDK import (~1 s) overlaps the engine's boot instead of following it
    sdk: dict = {}
    importer = threading.Thread(target=_import_sdk, args=(sdk,), name="sdk-import", daemon=True)
    importer.start()
    wait_for_server(proc, float(env("STARTUP_TIMEOUT", "600")))
    timeline.mark("serve_healthy")
    print(f"[worker] emberserve up in {time.monotonic() - t0:.1f} s", flush=True)
    importer.join()
    runpod = sdk["runpod"]
    client = httpx.AsyncClient(base_url=BASE_URL)
    max_concurrency = int(env("MAX_CONCURRENCY", "64"))
    timeline.mark("sdk_ready")
    print("[worker] timeline " + " ".join(f"{k}={v:.3f}" for k, v in timeline.snapshot()["marks"].items()),
          flush=True)
    runpod.serverless.start({
        "handler": make_handler(client, env("SERVED_MODEL_NAME", model_dir),
                                alive=lambda: proc.poll() is None),
        "return_aggregate_stream": True,
        "concurrency_modifier": lambda current: max_concurrency,
    })


if __name__ == "__main__":
    main()
