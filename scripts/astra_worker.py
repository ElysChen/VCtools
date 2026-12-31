"""One Astra benchmark or dataset attempt. The scheduler owns its GPU, process group and PFS handover."""
import argparse
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Video-Coder-RL/uni-agent/examples/video_coder"
CGUA = ROOT / "envs/CGUA"
RUNTIME = ROOT / "envs/runtime"
MODEL = "openai/gpt-6.3-astra"
ENDPOINT = "https://aihub-batch.prod.shu.team/v1"
SAMPLES = tuple(f"{i:02}" for i in range(1, 9))


class SetupError(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise SetupError(message)


def bootstrap(args):
    """Mirror the serial launcher's private runtime before importing the harness."""
    check(Path(sys.prefix) == CGUA and sys.flags.isolated and sys.flags.dont_write_bytecode,
          "Run with envs/CGUA/bin/python -IBu")
    for path in (CODE, CGUA, CGUA / "lib", CGUA / "components/vision",
                 *(RUNTIME / name for name in ("home", "tmp", "cache", "processes", "vision"))):
        check(path.is_dir() and path.resolve() == path, f"Missing or linked directory {path}")
    python = CGUA / "bin/python"
    vision = CGUA / "components/vision/bin/python"
    check(python.resolve().parent == CGUA / "bin" and vision.samefile(python)
          and os.access(ROOT / "envs/bpy-python", os.X_OK), "Check CGUA and Blender launchers")
    store = RUNTIME / "cuda-cache"
    if os.path.lexists(store):
        check(store.is_dir() and store.resolve() == store and stat.S_IMODE(store.stat().st_mode) == 0o700,
              "Expected private CUDA store")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ.clear()
    os.environ.update(
        PATH=f"{CGUA}/bin:/usr/bin:/bin", LANG="C.UTF-8", LC_ALL="C.UTF-8",
        HOME=str(RUNTIME / "home"), TMPDIR=str(RUNTIME / "tmp"), XDG_CACHE_HOME=str(RUNTIME / "cache"),
        VC_COLOR_ROOT=str(ROOT),
        VC_RENDER_DEVICE="GPU", VC_CUDA_STORE=str(store), VC_MODEL=MODEL, GPT_API_BASE=ENDPOINT,
        PYTHONPATH=str(CODE), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONSAFEPATH="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True", MSWEA_SILENT_STARTUP="1", OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="8", MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3",
    )
    if not (args.check_dataset or args.dataset_entry):
        os.environ["VC_OPENVID_ROOT"] = str((ROOT.parent.parent / "our_input_vc").resolve(strict=True))
    if not (args.check or args.check_dataset):
        # An explicit empty mask keeps Blender's GPU_FALLBACK path available on a CPU-only host.
        check(visible == "" or re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", visible or ""),
              "Expected one GPU UUID or an explicit empty mask")
        check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.cache_id), "Invalid CUDA cache ID")
        check(not os.path.lexists(RUNTIME / "cache" / ("cuda-" + args.cache_id)), "Use a fresh CUDA cache")
        os.environ.update(CUDA_VISIBLE_DEVICES=visible, VC_CUDA_CACHE_ID=args.cache_id)
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT), str(CODE)]


def stage(directory, name):
    marker = directory / ".stage"
    temporary = directory / ".stage.new"
    with temporary.open("x") as f:
        f.write(name + "\n")
    temporary.replace(marker)
    print("STAGE", name, flush=True)


def generate(directory, marker, key, port):
    # A generic task gets one preflight inside generate. Only benchmarks use a batch marker.
    cmd = [sys.executable, "-B", "-u", "-m", "video_coder_harness.generate",
           "--tasks", str(directory / "tasks.json"), "--output", str(directory / "run"),
           "--overlay", str(CODE / "configs/gpt_local.yaml"), "--workers", "1"]
    env = dict(os.environ, OPENAI_API_KEY=key)
    if marker is not None:
        cmd.extend(["--benchmark", "--batch-preflight", str(marker)])
        env.pop("VC_CUDA_STORE", None)  # Only the preflight needs the archive.
    if port is not None:
        env["HTTPS_PROXY"] = f"http://127.0.0.1:{port}"
    with (directory / "run.log").open("x") as log, subprocess.Popen(
            cmd, env=env, cwd=CODE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
        if os.geteuid() == 0:
            owner = directory.stat()
            os.fchown(log.fileno(), owner.st_uid, owner.st_gid)
        for line in proc.stdout:
            line = line.replace(key, "[redacted]")
            if re.search(r"authorization|api.key|bearer|sk-[a-zA-Z0-9_-]{6,}", line, re.I):
                line = "[filtered]\n"
            log.write(line[:2048])
            log.flush()
        return proc.wait()


def input_record(batch, args):
    if not args.dataset_entry:
        return batch.benchmark_record(args.sample)
    from astra_dataset import task_record
    path = args.directory / "input.json"
    check(path.is_file() and path.resolve() == path, "Missing or linked dataset entry")
    entry = batch.read(path)
    check(entry["id"] == args.sample and entry["task_id"] == "openvid_" + args.sample,
          "Dataset entry ID mismatch")
    return task_record(entry)


def run(batch, args, cfg, key):
    d = args.directory
    marker = None
    preflight_seconds = None
    if not args.dataset_entry:
        marker = d.parent / "preflight.json"
        stage(d, "preflight")
        fingerprint = batch.g.fingerprint(cfg)
        report = batch.g.blender_preflight(cfg["harness"])
        batch.save(marker, dict(fingerprint=fingerprint, report=report))

    # Dataset timing includes generate's internal preflight. Both modes exclude handover.
    clock = batch.start_clock()
    try:
        stage(d, "agent")
        path = d / "tasks.json"
        record = input_record(batch, args)
        batch.save(path, [record])
        task, = batch.load_tasks(path, benchmark=not args.dataset_entry)
        check(task.id == "openvid_" + args.sample and len(task.images) == 1, "Unexpected sample or image count")
        expected = batch.input_hash(task)
        rc = generate(d, marker, key, args.relay_port)
        stage(d, "publish")
        if args.dataset_entry:
            manifest = batch.read(d / "run/manifest.json")
            report = manifest["preflight"]
            preflight_seconds = report.get("seconds")
            batch.save(d / "preflight.json", dict(fingerprint=manifest["fingerprint"], report=report))
        check(input_record(batch, args) == record and batch.read(path) == [record]
              and batch.input_hash(task) == expected, "Input changed")
        result = batch.read(d / "run/tasks" / task.id / "result.json")
        if rc == 1 and result["status"] != "accepted":
            return 2 if result["exit_status"] in batch.g.FATAL_ERRORS else 1
        batch.publish(d, task, cfg, rc)
        return 0
    finally:
        batch.finish_clock(d, clock)
        if args.dataset_entry:
            timing = d / "timing.json"
            record = batch.read(timing)
            record.update(includes_preflight=True, preflight_seconds=preflight_seconds)
            tmp = d / "timing.json.part"
            batch.save(tmp, record)
            tmp.replace(timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", nargs="+", choices=SAMPLES)
    mode.add_argument("--check-dataset", action="store_true")
    mode.add_argument("--dataset-entry", action="store_true")
    parser.add_argument("--sample")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--cache-id")
    parser.add_argument("--relay-port", type=int)
    args = parser.parse_args()
    if args.check or args.check_dataset:
        check((not args.check or len(set(args.check)) == len(args.check)) and
              all(x is None for x in (args.sample, args.directory, args.cache_id, args.relay_port)),
              "Use --check with distinct sample IDs or --check-dataset alone")
    else:
        check(args.dataset_entry or args.sample in SAMPLES, "Expected a benchmark ID from 01 through 08")
        d = args.directory
        check(args.sample and args.cache_id and d and d.is_dir() and d.resolve() == d
              and (ROOT / "sft_data") in d.parents and d.parent.name == args.sample
              and re.fullmatch(r"attempt-[0-9]+", d.name), "Expected a dedicated sample attempt directory")
        marker = d / "preflight.json" if args.dataset_entry else d.parent / "preflight.json"
        check(not os.path.lexists(marker) and
              all(not os.path.lexists(d / n) for n in ("run", "tasks.json", "timing.json", "output.mp4", "run.log")),
              "Refusing a stale attempt")
        check(args.relay_port is None or 1024 <= args.relay_port <= 65535, "Invalid relay port")
    bootstrap(args)
    import run_our_bmk as batch
    cfg = batch.g.load_config(CODE / "configs/teacher.yaml", [CODE / "configs/gpt_local.yaml"])
    model = cfg["model"]
    check(model["model_name"] == MODEL and model["model_kwargs"]["api_base"] == ENDPOINT and
          model["model_kwargs"]["reasoning_effort"] == "high", "Unexpected Astra configuration")
    if args.check_dataset or args.dataset_entry:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.check_dataset:
        print("OFFLINE_CHECK_OK dataset")
        return 0
    if not args.dataset_entry:
        for sample in args.check or [args.sample]:
            batch.benchmark_record(sample)
    if args.check:
        print("OFFLINE_CHECK_OK", *args.check)
        return 0
    check(stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode), "Expected key via private pipe")
    key = sys.stdin.readline().rstrip("\r\n")
    check(key and key.isascii() and key.isprintable() and " " not in key, "Invalid key format")
    return run(batch, args, cfg, key)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("WORKER_ERROR", type(exc).__name__, str(exc) if isinstance(exc, SetupError) else "",
              file=sys.stderr)
        sys.exit(2)
