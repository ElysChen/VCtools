"""Independent batch telemetry. Inspect only the current cgroup and assigned workers/GPUs."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
from contextlib import ExitStack
from datetime import datetime, timezone
from threading import Event
import time
import uuid


BASE = "timestamp_utc session tick interval_seconds"
CPU = ("cpu_usage_seconds cpu_cores cpu_quota_cores cpu_quota_pct periods throttled_periods "
       "throttled_seconds memory_mib memory_peak_mib memory_limit_mib oom oom_kill "
       "active_workers blender_processes cgroup_version status")
GPU = ("gpu_uuid gpu_util_pct memory_used_mib memory_total_mib memory_util_pct "
       "power_w temperature_c compute_processes status")
WORKER = ("worker_id sample attempt gpu_uuid pid stage processes cpu_cores rss_mib "
          "blender_processes status")
GPU_ID = re.compile(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")
MIB = 1024 ** 2


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def number(value, divisor=1):
    try:
        n = float(value) / divisor
        return round(n, 6) if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def pairs(path):
    return {k: int(v) for k, v in re.findall(r"^(\w+) (\d+)$", read(path), re.M)}


def cgroups():
    """Resolve controller paths relative to the mounts in this namespace."""
    groups = {}
    for line in read(Path("/proc/self/cgroup")).splitlines():
        _, controllers, path = line.split(":", 2)
        for ctl in controllers.split(","):
            groups[ctl] = Path(path)
    paths = {}
    for line in read(Path("/proc/self/mountinfo")).splitlines():
        prefix, _, suffix = line.partition(" - ")
        if not suffix.startswith(("cgroup ", "cgroup2 ")):
            continue
        root, mount = map(Path, prefix.split()[3:5])
        controllers = [""] if suffix.startswith("cgroup2 ") else suffix.split()[2].split(",")
        for ctl in controllers:
            if ctl in groups:
                child = groups[ctl]
                if child.is_relative_to(root):
                    child = child.relative_to(root)
                else:
                    child = child.relative_to("/")
                if ".." not in child.parts:
                    paths[ctl] = mount / child
    return paths


def container(paths):
    unified = paths.get("")
    cpu = paths.get("cpu", unified)
    acct = paths.get("cpuacct", cpu)
    mem = paths.get("memory", unified)
    stat = pairs(cpu / "cpu.stat") if cpu else {}
    data = {"cgroup_version": 2 if unified else 1 if paths else None,
            "periods": stat.get("nr_periods"), "throttled_periods": stat.get("nr_throttled")}
    if cpu and acct:
        if cpu == unified:
            fields = read(cpu / "cpu.max").split()
            quota, period = fields if len(fields) == 2 else ("", "")
            data["cpu_usage_seconds"] = number(stat.get("usage_usec"), 1e6)
            data["throttled_seconds"] = number(stat.get("throttled_usec"), 1e6)
        else:
            quota, period = read(cpu / "cpu.cfs_quota_us"), read(cpu / "cpu.cfs_period_us")
            data["cpu_usage_seconds"] = number(read(acct / "cpuacct.usage"), 1e9)
            data["throttled_seconds"] = number(stat.get("throttled_time"), 1e9)
        if quota.isdigit() and period.isdigit() and int(period) and int(quota):
            data["cpu_quota_cores"] = number(quota, int(period))
    if mem:
        names = ("current", "peak", "max") if mem == unified else (
            "usage_in_bytes", "max_usage_in_bytes", "limit_in_bytes")
        for key, name in zip(("memory_mib", "memory_peak_mib", "memory_limit_mib"), names):
            value = read(mem / ("memory." + name))
            if value.isdigit() and int(value) < 2**60:
                data[key] = number(value, MIB)
        events = pairs(mem / ("memory.events" if mem == unified else "memory.oom_control"))
        data.update(oom=events.get("oom"), oom_kill=events.get("oom_kill"))
    return data


def smi(ids, query):
    # Do not pass credentials through the subprocess environment or record raw diagnostics.
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ}
    try:
        result = subprocess.run(["nvidia-smi", "--id=" + ",".join(ids), query,
                                 "--format=csv,noheader,nounits"], capture_output=True,
                                env=env, timeout=2, check=True, text=True)
        return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError, UnicodeError, csv.Error):
        return None


def cards(visible):
    ids = list(dict.fromkeys(s.strip() for s in visible.split(",") if GPU_ID.fullmatch(s.strip())))
    if not ids:
        return [{"status": "no_assigned_uuid"}]
    values = smi(ids, "--query-gpu=uuid,utilization.gpu,memory.used,memory.total,"
                      "utilization.memory,power.draw,temperature.gpu")
    apps = smi(ids, "--query-compute-apps=gpu_uuid,pid") if values else None
    by_id = {r[0].lower(): r[1:] for r in values or [] if len(r) == 7}
    rows = []
    for device in ids:
        row = {"gpu_uuid": device}
        data = by_id.get(device.lower())
        if data:
            row.update(zip(GPU.split()[1:7], map(number, data)))
            if apps is not None and all(len(r) == 2 and r[1].isdigit() for r in apps):
                row["compute_processes"] = len({pid for uid, pid in apps
                                                 if uid.lower() == device.lower() and pid.isdigit()})
        row["status"] = "unavailable" if not data else (
            "partial" if any(row.get(k) is None for k in GPU.split()[1:-1]) else "ok")
        rows.append(row)
    return rows


def process_tree(pid):
    """Aggregate this worker's live descendants. Never persist commands or environments."""
    todo, seen = [pid], set()
    count = rss = ticks = blender = 0
    mode = None
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        proc = Path("/proc") / str(current)
        fields = read(proc / "stat").rpartition(") ")[2].split()
        if len(fields) < 22 or fields[0] == "Z":
            if current == pid:
                return {}, None, None
            continue
        if current == pid:
            birth = fields[19]
        count += 1
        rss += int(fields[21])
        ticks += sum(map(int, fields[11:15]))  # include reaped children
        try:
            for file in (proc / "task").glob("*/children"):
                todo.extend(int(n) for n in read(file).split() if n.isdigit())
            with (proc / "cmdline").open("rb") as stream:
                args = stream.read(4096).split(b"\0")
            for i, arg in enumerate(args[:6]):
                if arg.rsplit(b"/", 1)[-1] == b"run_bpy.py" and i + 4 < len(args):
                    blender += 1
                    if args[i + 4] in (b"preflight", b"preview", b"final"):
                        mode = args[i + 4].decode()
                    break
        except OSError:
            if proc.exists():
                return {}, None, None
    return (dict(processes=count, rss_mib=number(rss * os.sysconf("SC_PAGE_SIZE"), MIB),
                 blender_processes=blender, stage=mode), birth, ticks / os.sysconf("SC_CLK_TCK"))


def rate(value, previous, dt):
    if value is not None and previous is not None and value >= previous and dt > 0:
        return round((value - previous) / dt, 5)


def worker_rows(directory, previous, dt):
    rows, current = [], {}
    try:
        active = json.loads((directory / "active.json").read_text())
        if not isinstance(active, dict):
            raise ValueError
        for worker, item in active.items():
            pid = item["pid"]
            if not isinstance(pid, int) or pid <= 0:
                raise ValueError
            info, birth, usage = process_tree(pid)
            key = (worker, pid, birth)
            current[key] = usage
            rows.append(dict(info, worker_id=worker, sample=item["sample"], attempt=item["attempt"],
                             pid=pid, gpu_uuid=item["gpu"], stage=info.get("stage") or item.get("stage"),
                             cpu_cores=rate(usage, previous.get(key), dt),
                             status="ok" if info else "unavailable"))
    except (OSError, ValueError, KeyError, TypeError):
        return [], {}, None, None
    total = sum(r["blender_processes"] for r in rows) if all(r["status"] == "ok" for r in rows) else None
    return rows, current, len(rows), total


def csv_output(stack, directory, name, fields):
    path = directory / (name + ".csv")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    output = stack.enter_context(os.fdopen(fd, "a", newline="", encoding="utf-8"))
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if os.fstat(fd).st_nlink != 1:
        raise ValueError("Expected a private monitoring file")
    if os.geteuid() == 0:
        owner = directory.stat()
        os.fchown(fd, owner.st_uid, owner.st_gid)
    writer = csv.DictWriter(output, (BASE + " " + fields).split(), lineterminator="\n")
    if not os.fstat(fd).st_size:
        writer.writeheader()
    return writer, output


def monitor(directory, interval, stop):
    paths, visible = cgroups(), os.getenv("CUDA_VISIBLE_DEVICES", "")
    session, previous_time, previous_usage, previous_workers = uuid.uuid4().hex[:12], None, None, {}
    with ExitStack() as stack:
        cpu = csv_output(stack, directory, "cpu_memory_usage", CPU)
        gpu = csv_output(stack, directory, "gpu_usage", GPU)
        workers = csv_output(stack, directory, "worker_usage", WORKER)
        tick = 0
        while not stop.is_set():
            now = time.monotonic()
            dt = now - previous_time if previous_time is not None else 0
            common = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), session=session,
                          tick=tick, interval_seconds=round(dt, 6))
            row = container(paths)
            rows, previous_workers, active, count = worker_rows(directory, previous_workers, dt)
            usage, quota = row.get("cpu_usage_seconds"), row.get("cpu_quota_cores")
            cores = rate(usage, previous_usage, dt)
            row.update(cpu_cores=cores, cpu_quota_pct=number(100 * cores, quota) if quota and cores is not None else None,
                       active_workers=active, blender_processes=count)
            row["status"] = "partial" if any(row.get(k) is None for k in CPU.split()[:-1]) else "ok"
            previous_time, previous_usage = now, usage
            for (writer, output), records in ((gpu, cards(visible)), (workers, rows), (cpu, [row])):
                writer.writerows({**common, **record} for record in records)
                output.flush()
            tick += 1
            stop.wait(max(0, interval - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--interval", type=float, default=1)
    args = parser.parse_args()
    path = args.batch_dir / "monitoring"
    if not path.is_absolute() or not path.is_dir() or path.resolve() != path:
        parser.error("Expected an existing, absolute batch monitoring directory without symlinks")
    if args.interval <= 0 or not math.isfinite(args.interval):
        parser.error("The sample interval must be positive and finite")
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    monitor(path, args.interval, stop)


if __name__ == "__main__":
    main()
