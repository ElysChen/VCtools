"""Single-Pod Astra scheduler. The original generation CLI runs once per attempt."""
import argparse
import asyncio
from collections import deque
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import shutil
import time
import uuid
from datetime import datetime, timezone

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
import astra_gateway as gateway
from astra_dataset import task_record
from astra_collection import Collection, digest, read, write_json

PY = sys.executable
WORKER = SCRIPTS / "astra_worker.py"


def args_for(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True, dest="run")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--samples", nargs="+", choices=[f"{i:02}" for i in range(1, 9)])
    source.add_argument("--dataset-root", type=Path, help="Directories with prompt.txt and first_frame.png")
    source.add_argument("--manifest", type=Path, help="JSONL with id, prompt, first_frame")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", nargs="+", help="Select specific dataset IDs, preserving source order")
    p.add_argument("--relay-reserve-minutes", type=int, default=60,
                   help="Stop issuing work this long before the optional relay expires")
    p.add_argument("--output-root", default="sft_data/Astra")
    p.add_argument("--session-id", help="Fresh --relay/--send-key ID for a resumed job (default: run ID)")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--workers-per-gpu", type=int, default=4)
    p.add_argument("--monitor-interval", type=float, default=1)
    p.add_argument("--startup-interval", type=float, default=20)
    for name in ("check", "allow-relay", "resume", "retry-failed"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args(argv)
    a.session_id = a.session_id or a.run
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", tag) for tag in (a.run, a.session_id)):
        p.error("Invalid run or session ID")
    if a.offset < 0 or a.limit < 0 or (a.ids and (a.offset or a.limit)):
        p.error("Select a nonnegative range or a list of dataset IDs")
    if a.samples and (a.offset or a.limit or a.ids):
        p.error("--offset/--limit/--ids only apply to dataset inputs")
    if not 0 < a.relay_reserve_minutes < gateway.RELAY_HOURS * 60:
        p.error("Reserve must be positive and shorter than the relay lifetime")
    if a.samples and len(set(a.samples)) != len(a.samples):
        p.error("Duplicate samples")
    if not 1 <= a.num_gpus <= 8 or not 1 <= a.workers_per_gpu <= 8:
        p.error("Expected 1-8 devices and 1-8 slots per device")
    if not (math.isfinite(a.monitor_interval) and a.monitor_interval > 0
            and math.isfinite(a.startup_interval) and a.startup_interval >= 0):
        p.error("Invalid monitoring or startup interval")
    if a.retry_failed and not a.resume:
        p.error("--retry-failed requires --resume")
    folder = Path(a.output_root)
    if not folder.parts or folder.parts[0] != "sft_data" or ".." in folder.parts:
        p.error("Choose a relative path under sft_data/")
    return a


def devices(requested):
    """Resolve CUDA ordinals inside the inherited visibility mask, never host indices."""
    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA device discovery failed (driver status {rc})")

    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return []
    rc = lib.cuInit(0)
    if rc == 100:  # CUDA_ERROR_NO_DEVICE
        return []
    check(rc)
    count = ctypes.c_int()
    check(lib.cuDeviceGetCount(ctypes.byref(count)))
    if not count.value:
        return []
    if count.value != requested:
        raise RuntimeError(f"Requested {requested} GPU(s), CUDA exposes {count.value}. Check the allocation.")
    out = []
    for idx in range(count.value):
        dev, raw, name = ctypes.c_int(), ctypes.create_string_buffer(16), ctypes.create_string_buffer(128)
        check(lib.cuDeviceGet(ctypes.byref(dev), idx))
        check(lib.cuDeviceGetName(name, len(name), dev))
        if b"A800" not in name.value:
            raise RuntimeError("Expected assigned A800 GPUs")
        check(lib.cuDeviceGetUuid(raw, dev))
        out.append("GPU-" + str(uuid.UUID(bytes=raw.raw)))
    if len(set(out)) != len(out):
        raise RuntimeError("Duplicate GPU UUID")
    return out


def owner_of(path):
    info = path.lstat()
    return info.st_uid, info.st_gid


def private_dir(path, owner, create):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Linked directory: {path}")
    if not path.exists():
        if not create:
            return
        try:
            path.mkdir(mode=0o700)
            if os.geteuid() == 0:
                os.chown(path, *owner, follow_symlinks=False)
        except FileExistsError:
            pass
    if not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != 0o700 or owner_of(path) != owner:
        raise ValueError(f"Expected a private developer-owned directory: {path}")


def handover(path, owner):
    """Never recurse over the entire batch or follow a link to a different run."""
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Invalid handover path")
    if os.geteuid() == 0:
        subprocess.run(["chown", "-hR", "-P", "--", "%d:%d" % owner, path], check=True)
    if owner_of(path) != owner or (path.is_dir() and any(owner_of(p) != owner for p in path.rglob("*"))):
        raise PermissionError("Incomplete owner handover")


def inputs(ids):
    root = ROOT.parent.parent / "our_input_vc"
    return {n: [digest(root/n/name) for name in ("prompt.txt", "first_frame.png")] for n in ids}


def published(d, n, expected=None):
    """Reconcile a worker interrupted after the original publish() but before handover."""
    try:
        td = d / "run/tasks" / ("openvid_" + n)
        timing, result = read(d / "timing.json"), read(td / "result.json")
        ext = read(td / "traj.json")["extensions"]
        return (timing["published"] and timing["trajectory_saved"] and result["status"] == "accepted"
                and result["task_id"] == "openvid_" + n and ext["status"] == "accepted"
                and ext["validation"]["complete"] and ext["input_sha256"]["id"] == result["task_id"]
                and (expected is None or ext["input_sha256"] == expected)
                and digest(d / "output.mp4") == result["execution"]["video"]["sha256"])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def cpu_groups():
    cpus = sorted(os.sched_getaffinity(0))
    groups = [cpus[i:i+6] for i in range(0, len(cpus)-5, 6)] or [cpus]
    # A Pod can see more CPUs than its cgroup may consume.
    try:
        from resource_monitor import cgroups, container
        quota = container(cgroups()).get("cpu_quota_cores")
        if quota:
            groups = groups[:max(1, int(quota // 6))]
    except (ImportError, OSError, ValueError, IndexError):
        pass
    return groups


def descendants(pid):
    # Blender and shell tools may create their own sessions. Pin only live descendants.
    pending, seen, handles = [pid], set(), []
    while pending and hasattr(os, "pidfd_open"):
        parent = pending.pop()
        for file in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                children = file.read_text().split()
            except OSError:
                continue
            for child in map(int, children):
                if child in seen:
                    continue
                seen.add(child)
                try:
                    fd = os.pidfd_open(child)
                except OSError:
                    continue
                try:
                    if str(child) in file.read_text().split():
                        handles.append(fd)
                        pending.append(child)
                        continue
                except OSError:
                    pass
                os.close(fd)
    return handles


async def terminate(proc):
    if proc.returncode is not None:
        return
    handles = descendants(proc.pid)

    def send(sig):
        for fd in handles:
            try:
                signal.pidfd_send_signal(fd, sig)
            except OSError:
                pass
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

    try:
        send(signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), 15)
        except TimeoutError:
            pass
        send(signal.SIGKILL)
        await proc.wait()
    finally:
        for fd in handles:
            os.close(fd)


class Batch:
    def __init__(self, args, owner):
        self.args, self.owner = args, owner
        self.root = ROOT / args.output_root / args.run
        self.mon = self.root / "monitoring"
        self.collection = None if args.samples else Collection(self.root, args)
        source = (self.collection.config if self.collection else
                  dict(samples=args.samples, input_sha256=inputs(args.samples)))
        self.config = dict(run_id=args.run, **source,
                           num_gpus=args.num_gpus, workers_per_gpu=args.workers_per_gpu,
                           startup_interval=args.startup_interval, monitor_interval=args.monitor_interval,
                           relay_hours=gateway.RELAY_HOURS)
        self.rows = {n: dict(status="pending", attempt=0)
                     for n in (args.samples or self.collection.entries)}
        self.relay_deadline = None
        self.next_snapshot = 0.0
        self.prior = self.prior_hours = 0
        self.active = {}
        self.queue = deque()
        self.state = "starting"
        self.stop = asyncio.Event()
        self.io_error = False
        self.started = time.monotonic()

    def event(self, kind, **detail):
        line = json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=kind, **detail))
        print(line, flush=True)
        for path in (self.root / "scheduler.log", self.mon / "events.jsonl"):
            with path.open("a") as f:
                if os.geteuid() == 0:
                    os.fchown(f.fileno(), *self.owner)
                f.write(line + "\n")

    def save(self, sample=None, *, periodic=False):
        now = time.monotonic()
        if self.collection:
            if sample is not None:
                self.collection.checkpoint(sample, self.rows[sample])
            if (sample is not None or periodic) and now < self.next_snapshot:
                return
            data = self.collection.counts(self.rows)
            self.next_snapshot = now + 30
        else:
            data = dict(samples=self.rows)
        elapsed = now - self.started
        write_json(self.root / "batch_status.json", dict(
            state=self.state, **data, elapsed_seconds=round(self.prior + elapsed, 3),
            gpu_hours=self.prior_hours + elapsed * self.args.num_gpus / 3600))

    def verified(self, n, d, row):
        expected = self.collection.entries[n]["input_sha256"] if self.collection else None
        if not published(d, n, expected):
            return False
        if self.collection:
            self.collection.verify(n, d, row)
        return True

    def prepare(self):
        cfg = self.root / "batch_config.json"
        if self.args.resume:
            if read(cfg) != self.config:
                raise ValueError("Batch configuration or inputs changed")
            old = read(self.root / "batch_status.json")
            if self.collection:
                self.collection.restore(self.rows, old.get("completed", 0))
            else:
                self.rows = old["samples"]
            self.prior, self.prior_hours = old["elapsed_seconds"], old["gpu_hours"]
        else:
            if self.collection:
                self.collection.create()
            write_json(cfg, self.config)
            self.save()
        for n, row in self.rows.items():
            if row["attempt"]:
                private_dir(self.root / n, self.owner, False)
                d = self.root / n / f"attempt-{row['attempt']:03}"
                if d.resolve() != d or not d.is_dir() or row["directory"] != str(d.relative_to(self.root)):
                    raise ValueError("Invalid previous attempt")
                previous = row.get("before_handover", row["status"])
                ok = self.verified(n, d, row)
                if previous in ("completed", "accepted") and not ok:
                    raise ValueError(f"Published files for {n} changed; inspect before resuming")
                if row["status"] == "completed" and row.get("handover") and ok:
                    continue
                if not row.get("handover") or row["status"] == "handover_failed":
                    self.transfer(n, d, row)
                    row.pop("before_handover", None)
                row["status"] = "completed" if ok else ("failed" if previous == "failed" else "interrupted")
                if self.collection:
                    self.collection.checkpoint(n, row)
                if ok or (row["status"] == "failed" and not self.args.retry_failed):
                    continue
            self.queue.append(n)
        if self.collection:
            self.collection.rebuild(self.rows)
        self.save()

    def transfer(self, n, d, row):
        marker = self.root / n / "preflight.json"
        if not self.collection and marker.exists():
            marker.replace(d / marker.name)
        (d / ".stage").unlink(missing_ok=True)
        handover(d, self.owner)
        row["handover"] = True

    def cleanup_cache(self, cache_id, proc, rc):
        # Only accept the in-memory ID created in this worker. Never delete from a resume record.
        if not re.fullmatch(r"astra-[0-9a-f]{32}", cache_id):
            raise ValueError("Invalid batch cache ID")
        cache = ROOT / "envs/runtime/cache" / ("cuda-" + cache_id)
        if not os.path.lexists(cache):
            return "absent"
        if cache.resolve() != cache or not cache.is_dir():
            raise ValueError("Invalid CUDA cache path")
        if proc is not None and rc in (0, 1, 2) and proc.returncode == rc:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                shutil.rmtree(cache)
                return "removed"
        # Interrupted workers may still have descendants using the cache.
        handover(cache, self.owner)
        return "retained"

    def draining(self):
        if self.relay_deadline is None or time.monotonic() < self.relay_deadline:
            return False
        if not self.stop.is_set():
            self.state = "draining"
            self.stop.set()
            self.event("relay_draining", pending=len(self.queue), reserve_minutes=self.args.relay_reserve_minutes)
            self.save()
        return True

    async def worker(self, slot, gpu, cpus, key, port):
        # Only the first launch on each slot is staggered. Refill idle slots immediately.
        if slot and self.args.startup_interval:
            try:
                await asyncio.wait_for(self.stop.wait(), self.args.startup_interval * slot)
            except TimeoutError:
                pass
        while self.queue and not self.stop.is_set():
            if self.draining():
                return
            n = self.queue.popleft()
            row = self.rows[n]
            entry = self.collection.entries[n] if self.collection else None
            try:
                if entry:
                    task_record(entry)
                elif inputs([n])[n] != self.config["input_sha256"][n]:
                    raise ValueError("Input changed")
            except (OSError, ValueError):
                self.queue.appendleft(n)
                self.stop.set()
                self.event("input_changed", sample=n)
                return
            private_dir(self.root / n, self.owner, True)
            attempt = row["attempt"] + 1
            d = self.root / n / f"attempt-{attempt:03}"
            while d.exists():  # A hard stop may have preceded the first status write.
                if d.is_symlink():
                    raise ValueError("Linked attempt")
                self.event("preserved_orphan", sample=n, attempt=attempt)
                attempt += 1
                d = self.root / n / f"attempt-{attempt:03}"
            d.mkdir(mode=0o700)
            if os.geteuid() == 0:
                os.chown(d, *self.owner)
            cache = "astra-" + uuid.uuid4().hex
            if os.path.lexists(ROOT / "envs/runtime/cache" / ("cuda-" + cache)):
                raise ValueError("Expected a new CUDA work cache")
            row.clear()
            row.update(status="running", worker=slot, gpu=gpu, attempt=attempt,
                       directory=str(d.relative_to(self.root)), handover=False, cache_id=cache)
            self.save(n)
            self.event("start", sample=n, worker=slot, gpu=gpu, attempt=attempt, cpus=cpus)
            cmd = [PY, "-IBu", WORKER, "--sample", n, "--directory", d, "--cache-id", cache]
            if port is not None:
                cmd += ["--relay-port", str(port)]
            proc, rc = None, None
            try:
                if entry:
                    write_json(d / "input.json", entry)
                    cmd.append("--dataset-entry")
                with (d / "launcher.log").open("xb") as log:
                    if os.geteuid() == 0:
                        os.fchown(log.fileno(), *self.owner)
                    proc = await asyncio.create_subprocess_exec(
                        *cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                        stdin=asyncio.subprocess.PIPE, stdout=log,
                        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
                    self.active[slot] = dict(pid=proc.pid, gpu=gpu, sample=n, attempt=attempt, stage="starting")
                    try:
                        os.sched_setaffinity(proc.pid, cpus)
                    except OSError as e:
                        self.event("affinity_unavailable", worker=slot, errno=e.errno)
                    await proc.communicate(key + b"\n")
                    rc = proc.returncode
                if rc == 0 and await asyncio.to_thread(self.verified, n, d, row):
                    row["status"] = "accepted"
                    self.save(n)
                else:
                    row["status"] = "failed"
                    if rc != 1:
                        self.stop.set()
                        self.event("halt_dispatch", sample=n, code=rc,
                                   reason="verification_failed" if rc == 0 else "worker_error")
            finally:
                if proc:
                    await terminate(proc)
                self.active.pop(slot, None)
                if row["status"] == "running":
                    row["status"] = "interrupted"
                try:
                    await asyncio.to_thread(self.transfer, n, d, row)
                    if row["status"] == "accepted":
                        row["status"] = "completed"
                except (OSError, ValueError, subprocess.CalledProcessError) as e:
                    self.stop.set()
                    row["before_handover"] = row["status"]
                    row["status"] = "handover_failed"
                    self.event("handover_error", sample=n, error=type(e).__name__)
                try:
                    row["cache_cleanup"] = await asyncio.to_thread(self.cleanup_cache, cache, proc, rc)
                except (OSError, ValueError, subprocess.CalledProcessError) as e:
                    row["cache_cleanup"] = "warning"
                    self.event("cache_cleanup_warning", sample=n, error=type(e).__name__)
                self.save(n)
                if self.collection and row["status"] == "completed":
                    self.collection.append(row)
                self.event(row["status"], sample=n, worker=slot, code=rc, cache_cleanup=row["cache_cleanup"])
            if not self.queue:
                self.stop.set()

    async def observe(self, monitor, relay):
        try:
            await self.watch(monitor, relay)
        except OSError as exc:
            self.io_error = True
            self.stop.set()
            print("Batch state I/O error, stopping new work:", type(exc).__name__, flush=True)

    async def watch(self, monitor, relay):
        while True:
            if relay is not None and not (relay / "ready").is_file():
                self.event("relay_lost")
                self.stop.set()
                relay = None
            if monitor and monitor.returncode is not None:
                self.event("monitor_stopped", code=monitor.returncode)
                monitor = None
            for info in self.active.values():
                stage = self.root / self.rows[info["sample"]]["directory"] / ".stage"
                try:
                    info["stage"] = stage.read_text().strip()
                except OSError:
                    pass
            write_json(self.mon / "active.json", self.active)
            self.draining()
            self.save(periodic=True)
            await asyncio.sleep(min(self.args.monitor_interval, 1))

    async def run(self, key, port):
        groups = cpu_groups()
        slots = self.gpus * self.args.workers_per_gpu if self.gpus else [""]
        self.state = "running"
        self.event("dispatch", slots=len(slots), devices=self.gpus, cpu_groups=groups[:len(slots)])
        try:
            async with asyncio.TaskGroup() as pool:
                for slot, gpu in enumerate(slots[:len(self.queue)]):
                    pool.create_task(self.worker(slot, gpu, groups[slot % len(groups)], key, port))
        finally:
            self.stop.set()
        self.save()
        return int(any(r["status"] != "completed" for r in self.rows.values()))

    async def summarize(self):
        try:
            await asyncio.to_thread(subprocess.run, [PY, "-IB", SCRIPTS / "resource_summary.py",
                                                     self.root], check=True, timeout=max(300, len(self.rows)))
        except (OSError, subprocess.SubprocessError) as e:
            self.event("summary_failed", error=type(e).__name__)
        for path in (self.root/"scheduler.log", self.mon):
            handover(path, self.owner)

    async def execute(self):
        self.prepare()
        if not self.queue:
            self.state = "finished"
            # A no-op resume should not dilute the original batch throughput.
            self.started = time.monotonic()
            self.save()
            self.event("nothing_pending")
            await self.summarize()
            return int(any(r["status"] != "completed" for r in self.rows.values()))
        self.gpus = devices(self.args.num_gpus)
        if not self.gpus:
            self.event("GPU_FALLBACK", action="No visible CUDA device; one CPU slot")
        relay = gateway.relay_directory(self.args.session_id)
        key_socket = Path("/tmp") / f"vc-astra-{self.args.session_id}" / "key.sock"
        self.event("starting_gateway", session_id=self.args.session_id, relay_hours=gateway.RELAY_HOURS)
        self.state = "authenticating"
        self.save()
        write_json(self.mon / "active.json", {})
        monitor = watcher = None

        async def dispatch(key, port):
            nonlocal watcher
            if port:
                # The relay atomically publishes ready immediately before its lifetime timer starts.
                started = (relay / "ready").stat().st_mtime
                remaining = gateway.RELAY_HOURS * 3600 - max(0, time.time() - started)
                self.relay_deadline = time.monotonic() + remaining - self.args.relay_reserve_minutes * 60
                self.event("relay_start", ready_epoch=started, remaining_seconds=round(remaining),
                           reserve_minutes=self.args.relay_reserve_minutes)
            watcher = asyncio.create_task(self.observe(monitor, relay if port else None))
            return await self.run(key, port)

        try:
            try:
                with (self.mon / "monitor.log").open("ab") as log:
                    monitor = await asyncio.create_subprocess_exec(
                        PY, "-IBu", SCRIPTS / "resource_monitor.py", self.root,
                        "--interval", str(self.args.monitor_interval),
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(self.gpus)),
                        stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                self.event("monitor_unavailable", error=type(e).__name__)
            code = await gateway.job(self.args, relay, key_socket, run_batch=dispatch)
            self.state = "stopped" if self.queue or self.io_error else "finished"
            return code or int(self.io_error)
        finally:
            self.stop.set()
            if watcher:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            if monitor:
                await terminate(monitor)
            if self.state not in ("finished", "stopped"):
                self.state = "interrupted"
            self.save()
            write_json(self.mon / "active.json", {})
            self.event("end", state=self.state)
            await self.summarize()


async def main(argv=None):
    args = args_for(argv)
    if Path.cwd() != ROOT or Path(sys.prefix) != ROOT / "envs/CGUA":
        raise ValueError("Run scripts/job_astra_parallel.sh from the CGUA checkout")
    owner = owner_of(ROOT / "our_bmk")
    private_dir(ROOT / "our_bmk", owner, False)
    if not owner[0] or os.geteuid() not in (0, owner[0]):
        raise ValueError("Use developer-owned our_bmk and a matching Pod identity")
    print(f"Astra Batch: optional relay expires after {gateway.RELAY_HOURS} h. Plan to finish before expiry.")
    check_args = ["--check", *args.samples] if args.samples else ["--check-dataset"]
    subprocess.run([PY, "-IB", WORKER, *check_args], check=True)
    batch = Batch(args, owner)
    path = ROOT
    for name in Path(args.output_root).parts:
        path /= name
        private_dir(path, owner, not args.check)
    if args.resume != batch.root.exists() or batch.root.is_symlink():
        raise ValueError("Use a new batch ID, or --resume for an existing batch")
    if args.check:
        if args.resume and read(batch.root/"batch_config.json") != batch.config:
            raise ValueError("Batch configuration or inputs changed")
        if args.resume and batch.collection:
            batch.collection.check_plan()
        print("PLAN", json.dumps(batch.config), batch.root)
        return 0
    if not args.resume:
        batch.root.mkdir(mode=0o700)
        if os.geteuid() == 0:
            os.chown(batch.root, *owner)
    private_dir(batch.root, owner, False)
    private_dir(batch.mon, owner, True)
    lock = os.open(batch.root/".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.geteuid() == 0:
            os.fchown(lock, *owner)
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
        return await batch.execute()
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(130)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Batch stopped: {exc}")
