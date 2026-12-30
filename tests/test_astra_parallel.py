"""Offline process-level tests. Never contact a model, relay or real GPU."""
import asyncio
import csv
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import astra_parallel as jobs

# This stand-in is invoked through the same private pipe and process boundary.
FAKE = r'''
import hashlib, json, os, sys, time
from pathlib import Path
opts = dict(zip(sys.argv[1::2], sys.argv[2::2]))
d = Path(opts["--directory"])
n = opts["--sample"]
key = sys.stdin.readline().strip()
assert key == "offline-canary" and key not in str(sys.argv) + str(os.environ)
(d.parent / "preflight.json").write_text("{}")
(d / "worker.json").write_text(json.dumps(dict(device=os.environ["CUDA_VISIBLE_DEVICES"],
    cache=opts["--cache-id"], start=time.monotonic(), pid=os.getpid())))
if (d.parents[1] / "barrier").exists():
    deadline = time.monotonic() + 20
    while len(list(d.parents[1].glob("*/attempt-001/worker.json"))) < 4:
        assert time.monotonic() < deadline
        time.sleep(.02)
time.sleep(float((d.parents[1] / "delay").read_text()))
code = int((d.parents[1] / "exits").read_text().split()[int(n)-1])
if code:
    sys.exit(code)
task = d / "run/tasks" / ("openvid_" + n)
task.mkdir(parents=True)
content = ("movie-" + n).encode()
(d / "output.mp4").write_bytes(content)
(d / "timing.json").write_text(json.dumps(dict(published=True, trajectory_saved=True, elapsed_seconds=1)))
(task / "traj.json").write_text(json.dumps(dict(extensions=dict(status="accepted", validation=dict(complete=True), input_sha256=dict(id="openvid_"+n)), messages=[])))
(task / "result.json").write_text(json.dumps(dict(status="accepted", task_id="openvid_"+n,
   execution=dict(video=dict(sha256=hashlib.sha256(content).hexdigest())))))
(d / "finish").write_text(str(time.monotonic()))
'''


class ParallelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        worker = self.base / "stub.py"
        worker.write_text(FAKE)
        self.enterContext(patch.object(jobs, "WORKER", worker))
        self.enterContext(patch.object(jobs, "ROOT", self.base))
        self.enterContext(patch.object(jobs, "inputs", lambda ids: dict.fromkeys(ids, "dummy")))
        self.owner = jobs.owner_of(self.base)
        self.root = self.base / "sft_data/Astra/offline"
        (self.root / "monitoring").mkdir(parents=True, mode=0o700)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def batch(self, *opts, samples="01 02 03 04 05 06 07 08", codes="0 0 0 0 0 0 0 0", delay=.15, slots=4):
        args = jobs.args_for(["--run-id", "offline", "--samples", *samples.split(),
                              "--startup-interval", "0", "--workers-per-gpu", str(slots), *opts])
        (self.root / "exits").write_text(codes)
        (self.root / "delay").write_text(str(delay))
        b = jobs.Batch(args, self.owner)
        b.gpus = ["GPU-" + str(jobs.uuid.UUID(int=i+1)) for i in range(args.num_gpus)]
        b.prepare()
        return b

    async def test_parallel_refill_and_resume(self):
        b = self.batch()
        (self.root / "barrier").touch()
        self.assertEqual(await b.run(b"offline-canary", None), 0)
        caches, times = set(), []
        for n, row in b.rows.items():
            self.assertEqual(row["status"], "completed")
            self.assertTrue(row["handover"])
            d = self.root / row["directory"]
            self.assertTrue((d / "preflight.json").exists())
            info = jobs.read(d / "worker.json")
            self.assertEqual(info["device"], b.gpus[0])
            caches.add(info["cache"])
            times.extend([(info["start"], 1), (float((d / "finish").read_text()), -1)])
        live = peak = 0
        for _, change in sorted(times):
            live += change
            peak = max(peak, live)
        self.assertEqual((peak, len(caches)), (4, 8))
        self.assertFalse(self.batch("--resume").queue)
        self.assertFalse(any(b"offline-canary" in f.read_bytes() for f in self.root.rglob("*") if f.is_file()))
        (self.root / "01/attempt-001/output.mp4").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.batch("--resume")

    async def test_two_masks_failure_and_explicit_retry(self):
        b = self.batch("--num-gpus", "2", codes="0 1 0 0 0 0 0 0", slots=2)
        self.assertEqual(await b.run(b"offline-canary", None), 1)
        self.assertEqual({r["gpu"] for r in b.rows.values()}, set(b.gpus))
        self.assertEqual([n for n,r in b.rows.items() if r["status"] != "completed"], ["02"])
        self.assertFalse(self.batch("--num-gpus", "2", "--resume", slots=2).queue)
        b = self.batch("--num-gpus", "2", "--resume", "--retry-failed", slots=2)
        self.assertEqual(list(b.queue), ["02"])
        self.assertEqual(await b.run(b"offline-canary", None), 0)
        self.assertTrue((self.root / "02/attempt-001/worker.json").exists())
        self.assertTrue((self.root / "02/attempt-002/output.mp4").exists())

    async def test_fatal_stops_dispatch(self):
        b = self.batch(codes="2 0 0 0 0 0 0 0", slots=1)
        self.assertEqual(await b.run(b"offline-canary", None), 1)
        self.assertEqual(len(b.queue), 7)
        self.assertTrue(b.rows["01"]["handover"])

    async def test_cancel_and_recover(self):
        b = self.batch(samples="01", delay=30)
        task = asyncio.create_task(b.run(b"offline-canary", None))
        async with asyncio.timeout(8):
            while not (self.root / "01/attempt-001/worker.json").exists():
                await asyncio.sleep(.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(b.rows["01"]["status"], "interrupted")
        b = self.batch("--resume", samples="01")
        self.assertEqual(await b.run(b"offline-canary", None), 0)
        self.assertEqual(b.rows["01"]["attempt"], 2)

    async def test_repair_permissions_without_regeneration(self):
        b = self.batch(samples="01")
        with patch.object(jobs, "handover", side_effect=PermissionError):
            self.assertEqual(await b.run(b"offline-canary", None), 1)
        self.assertEqual(b.rows["01"]["status"], "handover_failed")
        fixed = self.batch("--resume", samples="01")
        self.assertFalse(fixed.queue)
        self.assertEqual(fixed.rows["01"]["status"], "completed")
        self.assertEqual(fixed.rows["01"]["attempt"], 1)

    async def test_batch_telemetry_and_authentication(self):
        b = self.batch(samples="01 02", delay=.45)
        # Batch.execute() normally owns the initial preparation.
        b.args.resume = True
        async def mock_job(args, relay, key_socket, *, run_batch):
            return await run_batch(b"offline-canary", None)
        with patch.object(jobs, "devices", return_value=[]), \
             patch.object(jobs.gateway, "relay_directory", return_value=self.root / "unused"), \
             patch.object(jobs.gateway, "job", side_effect=mock_job) as auth:
            self.assertEqual(await b.execute(), 0)
            auth.assert_awaited_once()
        report = jobs.read(b.mon / "resource_summary.json")
        self.assertEqual(report["completed"], 2)
        self.assertGreater(report["ticks"], 0)
        with (b.mon / "gpu_usage.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["status"], "no_assigned_uuid")
        self.assertTrue((b.mon / "resource_summary.md").stat().st_size)

    def test_cpu_affinity_with_quota(self):
        with patch.object(jobs.os, "sched_getaffinity", return_value=set(range(8, 40))), \
             patch("resource_monitor.container", return_value={"cpu_quota_cores":12}):
            self.assertEqual(jobs.cpu_groups(), [list(range(8, 14)), list(range(14, 20))])

    async def test_changed_input_stops_before_dispatch(self):
        b = self.batch(samples="01")
        with patch.object(jobs, "inputs", return_value={"01":"changed"}):
            self.assertEqual(await b.run(b"offline-canary", None), 1)
        self.assertEqual(b.rows["01"]["attempt"], 0)

    async def test_gateway_one_auth_and_cleanup(self):
        from unittest.mock import AsyncMock, MagicMock
        from types import SimpleNamespace
        relay = self.root / "relay"
        relay.mkdir()
        proxy = MagicMock()
        proxy.sockets = [MagicMock()]
        proxy.sockets[0].getsockname.return_value = ("127.0.0.1", 12345)
        proxy.wait_closed = AsyncMock()
        http = MagicMock()
        http.__aenter__.return_value.get = AsyncMock(side_effect=[
            jobs.gateway.httpx.ConnectTimeout("offline"), SimpleNamespace(status_code=401)])
        callback = AsyncMock(return_value=0)
        with patch.object(jobs.gateway.httpx, "AsyncClient", return_value=http), \
             patch.object(jobs.gateway, "start_proxy", AsyncMock(return_value=proxy)), \
             patch.object(jobs.gateway, "receive_key", AsyncMock(return_value=b"offline-canary")) as auth:
            rc = await jobs.gateway.job(SimpleNamespace(allow_relay=True), relay, self.base / "socket",
                                        run_batch=callback)
        self.assertEqual(rc, 0)
        auth.assert_awaited_once()
        callback.assert_awaited_once_with(b"offline-canary", 12345)
        proxy.close.assert_called_once()
        self.assertTrue((relay / "finished").exists())
        self.assertEqual((jobs.gateway.RELAY_HOURS, jobs.gateway.CERT_DAYS), (48, 3))

    def test_reject_invalid_plan(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--samples","01","01"], ["--output-root","sft_data/../elsewhere"],
                          ["--monitor-interval","nan"], ["--retry-failed"]):
                with self.assertRaises(SystemExit):
                    jobs.args_for(["--run-id","test","--samples","01",*extra])


if __name__ == "__main__":
    unittest.main()
