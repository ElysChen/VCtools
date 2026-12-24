#!/usr/bin/env python3
"""Queue Qwen 02..08 with enhancement, then 02..08 with the original prompts.

Both --enhanced-01 and --raw-01 name existing run IDs, never paths. This
launcher reads their v2 locks and results. It never starts another 01.
"""
import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "our_bmk"
NUMBERS = tuple(f"{n:02}" for n in range(2, 9))
MODES = ("enhanced", "raw")


def private_runner():
    env = ROOT / "envs/vcColor"
    py = env / "bin/python"
    if env.resolve() != env or not py.is_file() or py.resolve().parent != env / "bin":
        sys.exit("Check project Python")
    if sys.prefix != str(env) or not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        keep = {k: os.environ[k] for k in ("SILICONFLOW_API_KEY", "VC_OPENVID_ROOT") if k in os.environ}
        os.execve(py, [str(py), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]], keep)
    sys.path.insert(0, str(ROOT))
    import run_qwen_01_no_enhancement as raw
    return raw.load_runner()


def check_id(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise argparse.ArgumentTypeError("Invalid run ID")
    return name


def check_source(sf, source, enabled):
    run = source / "01/run"
    if run.resolve() != run or not (run / ".lock").is_file():
        raise ValueError("Expected a live or completed 01 run")
    cfg = sf.batch.read(run / "manifest.json")["config"]
    if (cfg["model"]["model_name"] != sf.MODEL or cfg["enhancement"]["enabled"] is not enabled
            or cfg["model"]["model_kwargs"].get("enable_thinking") is not False):
        raise ValueError("Wrong model, thinking or enhancement setting on 01")
    if sf.batch.read(source / "01/tasks.json") != [sf.batch.benchmark_record("01")]:
        raise ValueError("01 input mismatch")


def wait_for_01(sf, source):
    # run_one owns this exclusive lock through final rendering AND publication.
    run = source / "01/run"
    with (run / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        summary = sf.batch.read(run / "summary.json")
        result = sf.batch.read(run / "tasks/openvid_01/result.json")
        if summary["all_selected_tasks"] != {result["status"]: 1}:
            raise ValueError("Incomplete 01 result")
        if result["status"] == "accepted" and not (source / "01/output.mp4").is_file():
            raise ValueError("Missing accepted 01 video")
        return result["status"], result["exit_status"]


def run_queue(sf, key, sources, base):
    configs = {}
    for mode in MODES:
        check_source(sf, sources[mode], mode == "enhanced")
        cfg = sf.config()
        cfg["enhancement"]["enabled"] = mode == "enhanced"
        sf.g.enhancement.validate_config(cfg)
        cfg["siliconflow"]["queue_script_sha256"] = sf.g.file_sha256(Path(__file__))
        configs[mode] = cfg
    inputs = {}
    for n in NUMBERS:
        entry = sf.batch.benchmark_record(n)
        inputs[n] = (entry, sf.g.file_sha256(Path(entry["first_frame"])))
    if base.exists() or base.is_symlink():
        sys.exit("Use a fresh queue run ID")
    if not key:
        if not sys.stdin.isatty():
            sys.exit("Set SILICONFLOW_API_KEY or use an interactive terminal")
        key = getpass.getpass("SiliconFlow API key (hidden): ").strip()
    if not key:
        sys.exit("Empty SiliconFlow key")
    base.mkdir()
    state = dict(sources={k: p.name for k,p in sources.items()}, model=sf.MODEL, results={})
    fatal = set(sf.g.FATAL_ERRORS) | {"ThinkingDetected", "ProtocolError"}

    def event(stage, mode="", number="", status=""):
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state.update(stage=stage, mode=mode, number=number, status=status, utc=now)
        tmp = base / "status.part"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        tmp.replace(base / "status.json")
        line = " ".join((now, stage, mode, number, status)).strip()
        with (base / "queue.log").open("a") as stream:
            print(line, file=stream)
        print(line, flush=True)

    mode = number = ""
    try:
        for mode in MODES:
            number = "01"
            event("waiting", mode, number)
            status, reason = wait_for_01(sf, sources[mode])
            state["results"][mode] = {"01": dict(status=status, exit_status=reason)}
            event("source_finished", mode, number, status)
            if reason in fatal:
                raise RuntimeError("Fatal 01 provider error")
            cfg = configs[mode]
            group = base / mode
            group.mkdir()
            number = ""
            event("preflight", mode)
            preflight = sf.g.blender_preflight(cfg["harness"])
            fingerprint = sf.g.fingerprint(cfg)
            sf.batch.save(group / "preflight.json", dict(fingerprint=fingerprint, report=preflight))
            for number in NUMBERS:
                entry = sf.batch.benchmark_record(number)
                if (entry, sf.g.file_sha256(Path(entry["first_frame"]))) != inputs[number]:
                    raise ValueError("Input changed")
                if sf.g.fingerprint(cfg) != fingerprint:
                    raise ValueError("Project changed within batch")
                event("running", mode, number)
                os.environ["OPENAI_API_KEY"] = key
                try:
                    outcome = sf.run_one(group, number, cfg, preflight)
                finally:
                    os.environ.pop("OPENAI_API_KEY", None)
                record = sf.batch.read(group / number / "run/tasks" / ("openvid_" + number) / "result.json")
                state["results"][mode][number] = dict(status=record["status"], exit_status=record["exit_status"],
                    seconds=record["seconds"], enhancement=record["enhancement"]["status"])
                event("finished", mode, number, outcome)
                if outcome in fatal:
                    raise RuntimeError("Fatal provider error")
        failed = sum(r["status"] != "accepted" for g in state["results"].values() for r in g.values())
        event("complete", status=f"failed_including_01={failed}")
        return int(bool(failed))
    except (Exception, KeyboardInterrupt) as exc:
        event("stopped", mode, number, type(exc).__name__)
        return 1


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enhanced-01", required=True, type=check_id)
    p.add_argument("--raw-01", required=True, type=check_id)
    p.add_argument("--run-id", required=True, type=check_id)
    args = p.parse_args()
    sf, key = private_runner()
    return run_queue(sf, key, {"enhanced": OUTPUT / args.enhanced_01, "raw": OUTPUT / args.raw_01},
                     OUTPUT / args.run_id)


if __name__ == "__main__":
    sys.exit(main())
