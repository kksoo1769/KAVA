"""Start one `openai_compatible` model of the model registry as a vLLM OpenAI-compatible server on a GPU node.

Run with the vLLM environment's Python inside an existing Slurm allocation, from the repository root:
  srun --jobid <id> --overlap <vLLM env>/bin/python -m tools.klava_curation.serve_local \
      --registry <abs registry> --model <registry name> --download-dir <node-local dir> --endpoint-dir <NFS dir> \
      --tensor-parallel-size 1 --port 8000 --max-model-len 32768 --cuda-devices 0
The entry's checkpoint is downloaded at the entry's `revision` into the node-local hub cache (HF_HUB_CACHE and
HF_XET_CACHE under --download-dir; HF_HOME and its login token stay where they are) and served offline under its own
name and that revision, so /v1/models reports it as `root` (local_backend checks it) and the endpoint file records the
revision. Its precision must match the checkpoint's quantization config. The entry's `reasoning_parser`, `max_images`
and `trust_remote_code` go to the server. Only PASSTHROUGH_OPTIONS and PASSTHROUGH_FLAGS, spelled exactly, pass through
to vLLM, e.g. `--data-parallel-size N` for N replicas behind one port, each on --tensor-parallel-size of the
--cuda-devices GPUs. Once /v1/models lists the served name, <endpoint-dir>/<model>.json records host, port, pid,
checkpoint and data parallel size, and the base_url to put into the registry entry is printed. The server log is
<endpoint-dir>/<model>.log. vLLM runs in its own process group; SIGTERM or SIGINT (scancel, Ctrl-C) stops the whole
group and marks the endpoint file stopped. No original data passes through here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from . import model_registry

# Registry precisions of unquantized weights and the dtype vLLM loads them in; a quantized checkpoint (fp8, int4, ...)
# declares its method in config.json, which vLLM reads by itself.
DTYPES = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "float16": "float16"}
PRECISION_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "w4a16": "int4", "w8a8": "int8"}
# The download dir and a local checkpoint must not be on one of these file systems (fuse.* included), as /proc/mounts
# names them; when the mount table cannot be read, nothing is refused.
MOUNTS = Path("/proc/mounts")
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "lustre", "gpfs", "beegfs", "ceph", "9p", "afs", "virtiofs", "fuse",
              "gfs2", "ocfs2", "wekafs", "orangefs", "pvfs2"}
# The only vLLM arguments passed through after `--`, as `--name value` or `--name=value` (options) or alone (flags).
# Everything else that decides what is served comes from the registry entry or this launcher, and vLLM's parser also
# takes prefixes, short options, dotted JSON fields and --config files, so nothing else passes. A setting that can change
# answers (e.g. a quantized KV cache) belongs to the registry entry, not here.
PASSTHROUGH_OPTIONS = {"--data-parallel-size", "--max-num-seqs", "--max-num-batched-tokens"}
PASSTHROUGH_FLAGS = {"--enable-prefix-caching", "--no-enable-prefix-caching"}
POLL_SECONDS = 5.0
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def parse(argv=None):
    parser = argparse.ArgumentParser(description="모델 레지스트리의 openai_compatible 모델 하나를 vLLM 서버로 띄운다(Slurm 할당 안에서 실행)")
    parser.add_argument("--registry", required=True, help="모델 레지스트리 JSON의 절대 경로")
    parser.add_argument("--model", required=True, help="레지스트리의 모델 이름(openai_compatible)")
    parser.add_argument("--download-dir", required=True, help="체크포인트와 허브 캐시를 둘 노드 로컬 폴더(네트워크 파일 시스템은 거부)")
    parser.add_argument("--endpoint-dir", required=True, help="endpoint JSON과 로그를 쓸 공유 폴더")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--cuda-devices", required=True, help="CUDA_VISIBLE_DEVICES 값, 예: 0,1")
    parser.add_argument("--startup-timeout", type=float, default=3600.0, help="/v1/models가 답할 때까지 기다릴 초")
    parser.add_argument("--poll-seconds", type=float, default=POLL_SECONDS, help="준비 확인 간격(초)")
    parser.add_argument("--vllm", default=str(Path(sys.executable).with_name("vllm")), help="vllm 실행 파일")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="-- 뒤의 인자는 vllm serve에 그대로 넘긴다")
    args = parser.parse_args(argv)
    for name in ("registry", "download_dir", "endpoint_dir"):
        if not Path(getattr(args, name)).is_absolute():
            parser.error("--%s는 절대 경로여야 합니다." % name.replace("_", "-"))
    if network_fs(args.download_dir):
        parser.error("--download-dir는 노드 로컬 디스크여야 합니다(네트워크 파일 시스템 %s는 거부)." % network_fs(args.download_dir))
    if not 0 < args.gpu_memory_utilization <= 1 or not 0 < args.port < 65536 or args.tensor_parallel_size < 1:
        parser.error("--gpu-memory-utilization은 (0, 1], --port는 1~65535, --tensor-parallel-size는 1 이상입니다.")
    args.extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    options, refused = passthrough(args.extra)
    if refused is not None:
        parser.error("-- 뒤에는 다음 vLLM 인자만 정확한 이름으로 넘길 수 있습니다(값은 `--이름 값` 또는 `--이름=값`): %s. 거부한 인자: %s"
                     % (", ".join(sorted(PASSTHROUGH_OPTIONS | PASSTHROUGH_FLAGS)), refused))
    if not re.fullmatch(r"[1-9]\d*", options.get("--data-parallel-size", "1")):
        parser.error("--data-parallel-size는 1 이상의 정수입니다.")
    args.data_parallel_size = int(options.get("--data-parallel-size", "1"))
    if (not re.fullmatch(r"\d+(,\d+)*", args.cuda_devices)
            or len(args.cuda_devices.split(",")) < args.tensor_parallel_size * args.data_parallel_size):
        parser.error("--cuda-devices는 쉼표로 구분한 GPU 번호이며, 그 수가 --tensor-parallel-size × --data-parallel-size 이상이어야 합니다.")
    return args


def network_fs(path):
    """The type of the file system that holds path when it is a network one (NETWORK_FS or fuse.*), else None."""
    try:
        lines = MOUNTS.read_text().splitlines()
    except OSError:
        return None
    path, found = Path(path).resolve(), (-1, None)
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        point = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[1]))  # \040 is a space
        if (point == path or point in path.parents) and len(point.parts) >= found[0]:
            found = (len(point.parts), fields[2])  # the deepest mount point, the later one when stacked
    kind = found[1]
    return kind if kind in NETWORK_FS or (kind or "").startswith("fuse.") else None


def passthrough(extra):
    """({name: value} of the passthrough arguments, None) with None for a flag and the last value of a repeated option,
    as vLLM reads them, or (None, the first argument that is not allowed)."""
    options, rest = {}, list(extra)
    while rest:
        arg = rest.pop(0)
        name, equals, value = arg.partition("=")
        if arg in PASSTHROUGH_FLAGS:
            options[arg] = None
            continue
        if name not in PASSTHROUGH_OPTIONS:
            return None, arg
        if not equals:
            value = rest.pop(0) if rest else ""
        if not value or value.startswith("-"):
            return None, arg
        options[name] = value
    return options, None


def entry_of(registry, name, max_model_len):
    entry = model_registry.load(registry).models.get(name)
    if entry is None or entry.kind != "openai_compatible":
        raise SystemExit("registry_model_not_openai_compatible:" + name)
    if max_model_len <= entry.max_tokens:
        raise SystemExit("max_model_len_must_exceed_registry_max_tokens:%d<=%d" % (max_model_len, entry.max_tokens))
    if Path(entry.checkpoint).is_absolute() and network_fs(entry.checkpoint):
        raise SystemExit("checkpoint_on_shared_storage:%s:%s" % (network_fs(entry.checkpoint), entry.checkpoint))  # serve from the node-local disk
    if not Path(entry.checkpoint).is_absolute() and not entry.revision:
        raise SystemExit("hub_checkpoint_without_revision:" + name)
    return entry


def hub_environment(download_dir):
    """The hub cache and xet chunks on the node-local disk for the download and the server alike; HF_HOME (with the
    token `hf auth login` saved) stays where it is."""
    root = Path(download_dir)
    return {"HF_HUB_CACHE": str(root / "hf-hub"), "HF_XET_CACHE": str(root / "hf-xet")}


def fetch(checkpoint, download_dir, revision=None):
    """A local checkpoint directory as it is, or the hub snapshot of exactly that revision in the node-local hub cache."""
    if Path(checkpoint).is_absolute():
        if not (Path(checkpoint) / "config.json").is_file():
            raise SystemExit("local_checkpoint_without_config:" + checkpoint)
        return Path(checkpoint)
    os.environ.update(hub_environment(download_dir))
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=checkpoint, revision=revision, cache_dir=hub_environment(download_dir)["HF_HUB_CACHE"]))


def checkpoint_precision(config):
    """The weight precision a checkpoint's config.json declares: "unquantized", "fp8", "fp4", "int4", "int8", or
    "unknown:<method>"."""
    quantization = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config")
    if not quantization:
        return "unquantized"
    method = str(quantization.get("quant_method") or "").lower()
    if method == "compressed-tensors":
        weights = [g.get("weights") or {} for g in (quantization.get("config_groups") or {}).values()]
        kinds = {("fp" if w.get("type") == "float" else "int") + str(w.get("num_bits")) for w in weights if w.get("num_bits")}
        return kinds.pop() if len(kinds) == 1 else "unknown:compressed-tensors"
    if method in ("awq", "gptq", "awq_marlin", "gptq_marlin", "auto-round", "autoround"):
        return "int%d" % int(quantization.get("bits") or quantization.get("w_bit") or 4)
    if method in ("fp8", "fbgemm_fp8", "ptpc_fp8"):
        return "fp8"
    if method == "modelopt":
        algorithm = str(quantization.get("quant_algo") or "").lower()
        return "fp8" if "fp8" in algorithm else "fp4" if "fp4" in algorithm else "unknown:modelopt"
    if method == "bitsandbytes":
        return "int4" if quantization.get("load_in_4bit") else "int8"
    if method == "mxfp4":
        return "fp4"
    return "unknown:" + method


def check_precision(precision, config):
    """The registry precision must be what the checkpoint holds (bf16/fp16 for unquantized weights)."""
    declared = PRECISION_ALIASES.get(precision.lower(), precision.lower())
    held = checkpoint_precision(config)
    if (held == "unquantized" and declared in ("bf16", "fp16")) or held == declared:
        return held
    raise SystemExit("precision_does_not_match_checkpoint:registry=%s,checkpoint=%s" % (precision, held))


def model_family(path):
    """(model_type, architectures, config) from the checkpoint's config.json."""
    config = json.loads((Path(path) / "config.json").read_text())
    return str(config.get("model_type") or ""), list(config.get("architectures") or []), config


def available_parsers():
    """Reasoning parser names this vLLM registers (empty when vLLM is not importable, e.g. in the harness environment)."""
    try:
        from vllm.reasoning import ReasoningParserManager
        return list(ReasoningParserManager.list_registered())
    except Exception:
        return []


def command(args, entry, model, parser):
    value = [args.vllm, "serve", str(model), "--served-model-name", entry.served_name, "--host", "0.0.0.0",
             "--port", str(args.port), "--tensor-parallel-size", str(args.tensor_parallel_size),
             "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", str(args.gpu_memory_utilization),
             "--limit-mm-per-prompt", json.dumps({"image": entry.max_images or model_registry.DEFAULT_MAX_IMAGES})]
    if parser:
        value += ["--reasoning-parser", parser]
    if entry.revision:  # weights, tokenizer and remote code all at the registry's commit
        value += ["--revision", entry.revision, "--tokenizer-revision", entry.revision, "--code-revision", entry.revision]
    if entry.precision.lower() in DTYPES:
        value += ["--dtype", DTYPES[entry.precision.lower()]]
    if entry.trust_remote_code:
        value.append("--trust-remote-code")
    return value + list(args.extra)


def environment(args):
    env = dict(os.environ)
    env.update(hub_environment(args.download_dir))
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_devices
    # Compile caches stay on the node-local disk; the checkpoint is in the local hub cache, so no hub access is needed.
    env.setdefault("VLLM_CACHE_ROOT", str(Path(args.download_dir) / "vllm-cache"))
    env["HF_HUB_OFFLINE"] = "1"
    return env


def name_of(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def write_endpoint(path, record):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def wait_ready(port, served_name, process, timeout, poll=POLL_SECONDS):
    """The /v1/models entry of the served name once the local server lists it; fails when the server exits first."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server_exited_before_ready:%s" % process.returncode)
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=10) as reply:
                listed = json.loads(reply.read()).get("data", [])
            served = next((m for m in listed if isinstance(m, dict) and m.get("id") == served_name), None)
            if served is not None:
                return served
        except (OSError, ValueError, AttributeError):
            pass
        time.sleep(poll)
    raise RuntimeError("server_not_ready_within_%ds" % timeout)


def signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)  # vLLM's own process group: the API server and its engine workers
    except (ProcessLookupError, PermissionError):
        pass


def stop(process, record, path, grace=60.0):
    """Stop the server's whole process group (SIGTERM, then SIGKILL after the grace period), ignoring further stop
    signals meanwhile, and mark the endpoint file stopped."""
    try:
        previous = {signum: signal.signal(signum, signal.SIG_IGN) for signum in STOP_SIGNALS}
    except ValueError:
        previous = {}  # not the main thread: nothing to ignore here
    try:
        if process.poll() is None:
            signal_group(process, signal.SIGTERM)
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
        signal_group(process, signal.SIGKILL)  # workers that outlived the API server
        process.wait()
        record.update(status="stopped", stopped_at=datetime.now(timezone.utc).isoformat(), exit_code=process.returncode)
        write_endpoint(path, record)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def start(args, state, popen=subprocess.Popen, fetch=fetch, parsers=available_parsers):
    """Download, start and wait for the server; `state` holds the process, record and endpoint path as soon as they
    exist, so a stop signal at any point stops what was started."""
    entry = entry_of(args.registry, args.model, args.max_model_len)
    endpoint_dir = Path(args.endpoint_dir)
    endpoint_dir.mkdir(parents=True, exist_ok=True)
    path, log_path = endpoint_dir / (name_of(args.model) + ".json"), endpoint_dir / (name_of(args.model) + ".log")
    Path(args.download_dir).mkdir(parents=True, exist_ok=True)
    local = fetch(entry.checkpoint, args.download_dir, entry.revision)
    model_type, architectures, config = model_family(local)
    held = check_precision(entry.precision, config)
    available = parsers()
    if entry.reasoning_parser and available and entry.reasoning_parser not in available:
        raise SystemExit("reasoning_parser_not_in_vllm:" + entry.reasoning_parser)
    host = socket.getfqdn()
    record = {"status": "starting", "model": args.model, "served_name": entry.served_name, "checkpoint": entry.checkpoint,
              "revision": entry.revision, "trust_remote_code": bool(entry.trust_remote_code),
              "precision": entry.precision, "checkpoint_precision": held, "local_path": str(local),
              "model_type": model_type, "architectures": architectures, "reasoning_parser": entry.reasoning_parser,
              "max_images": entry.max_images or model_registry.DEFAULT_MAX_IMAGES,
              "host": host, "port": args.port, "base_url": "http://%s:%d/v1" % (host, args.port),
              "tensor_parallel_size": args.tensor_parallel_size, "data_parallel_size": args.data_parallel_size,
              "max_model_len": args.max_model_len,
              "cuda_devices": args.cuda_devices, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "log": str(log_path), "started_at": datetime.now(timezone.utc).isoformat()}
    # A local checkpoint is served from its path; a hub checkpoint by its id from the local cache (its /v1/models root).
    argv = command(args, entry, entry.checkpoint, entry.reasoning_parser)
    record["command"] = argv
    with open(log_path, "a") as log:
        log.write("[serve_local] %s %s\n" % (record["started_at"], json.dumps(argv)))
        log.flush()
        # No stop signal between the spawn and the state update: either nothing started or the state knows the process.
        signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
        try:
            # The child inherits the blocked mask; it unblocks the stop signals before exec so it can be stopped.
            process = popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment(args),
                            start_new_session=True, preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS))
            record["pid"] = process.pid
            state.update(process=process, record=record, path=path)
            write_endpoint(path, record)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
    try:
        served = wait_ready(args.port, entry.served_name, process, args.startup_timeout, args.poll_seconds)
    except KeyboardInterrupt:
        raise  # main() stops what the state holds
    except BaseException as exc:
        stop(process, record, path)
        state.clear()
        record.update(status="failed", reason=str(exc)[:300])
        write_endpoint(path, record)
        raise
    record.update(status="ready", ready_at=datetime.now(timezone.utc).isoformat(), served_root=served.get("root"),
                  served_max_model_len=served.get("max_model_len"))
    write_endpoint(path, record)
    return process, record, path


def main(argv=None):
    args = parse(argv)
    state = {}

    def interrupt(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    for signum in STOP_SIGNALS:
        signal.signal(signum, interrupt)
    try:
        process, record, path = start(args, state)
        print(record["base_url"], flush=True)
        process.wait()
        record.update(status="exited", stopped_at=datetime.now(timezone.utc).isoformat(), exit_code=process.returncode)
        write_endpoint(path, record)
        return process.returncode or 1
    except BaseException as exc:
        if state:  # whatever ended the launcher, the server it started stops with it
            stop(state["process"], state["record"], state["path"])
        if isinstance(exc, KeyboardInterrupt):
            return 0
        raise


if __name__ == "__main__":
    raise SystemExit(main())
