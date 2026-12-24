#!/usr/bin/env python3
"""Run only OpenVid 01 with SiliconFlow Qwen, original text and first frame.

    python3 run_qwen_01_no_enhancement.py [--run-id fresh_name]

One paid benchmark. Set SILICONFLOW_API_KEY or use the hidden terminal prompt.
The normal v2 launcher and YAML files are unchanged.
"""
import argparse
import getpass
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
SAMPLE = "01"


def load_runner():
    """Start in the project interpreter before importing the existing launcher."""
    private = ROOT / "envs/runtime"
    env = ROOT / "envs/vcColor"
    python = env / "bin/python"
    if not python.is_file() or python.resolve().parent != env / "bin" or env.resolve() != env:
        sys.exit("Missing private interpreter. See use_readme.md.")
    if sys.prefix != str(env) or not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        keep = {k: os.environ[k] for k in ("SILICONFLOW_API_KEY", "VC_OPENVID_ROOT") if k in os.environ}
        os.execve(python, [str(python), "-IBu", str(Path(__file__).resolve()), *sys.argv[1:]], keep)
    settings = {k: os.environ[k] for k in ("SILICONFLOW_API_KEY", "VC_OPENVID_ROOT") if k in os.environ}
    os.environ.clear()
    os.environ.update(settings, HOME=str(private / "home"), TMPDIR=str(private / "tmp"),
                      XDG_CACHE_HOME=str(private / "cache"), LITELLM_LOCAL_MODEL_COST_MAP="True",
                      MSWEA_SILENT_STARTUP="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="8",
                      PATH=f"{env}/bin:/usr/bin:/bin", LANG="C.UTF-8")
    sys.path.insert(0, str(ROOT))
    import run_siliconflow as sf
    return sf, sf.bootstrap().strip()


def config(sf):
    cfg = sf.config()
    cfg["enhancement"]["enabled"] = False
    sf.g.enhancement.validate_config(cfg)
    cfg["siliconflow"]["launch_script_sha256"] = sf.g.file_sha256(Path(__file__))
    return cfg


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="New output directory name under our_bmk")
    args = parser.parse_args()
    name = args.run_id or time.strftime("sf_qwen38_27b_01_noenh_%Y%m%d_%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        parser.error("Invalid run ID")
    sf, key = load_runner()
    cfg = config(sf)
    base = ROOT / "our_bmk" / name
    if base.exists() or base.is_symlink():
        parser.error("Use a fresh run ID")
    sf.batch.benchmark_record(SAMPLE)
    if not key:
        if not sys.stdin.isatty():
            parser.error("Set SILICONFLOW_API_KEY or use an interactive terminal")
        key = getpass.getpass("SiliconFlow API key (hidden): ").strip()
    if not key:
        parser.error("Empty SiliconFlow API key")
    base.mkdir()
    print(f"SiliconFlow {sf.MODEL}, sample=01, enhancement=false, enable_thinking=false, output: {base}")
    preflight = sf.g.blender_preflight(cfg["harness"])
    sf.batch.save(base / "preflight.json", dict(fingerprint=sf.g.fingerprint(cfg), report=preflight))
    os.environ["OPENAI_API_KEY"] = key
    try:
        status = sf.run_one(base, SAMPLE, cfg, preflight)
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
    if status != "accepted":
        sys.exit(f"FAILED 01 {status}")
    print("ACCEPTED 01")


if __name__ == "__main__":
    main()
