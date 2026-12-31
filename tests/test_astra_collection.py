"""Offline coverage of the dataset entry point. No model, relay, CUDA or Blender."""
import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "Video-Coder-RL/uni-agent/examples/video_coder")]
import astra_parallel as jobs
import astra_worker as worker
import resource_summary as summary
from astra_dataset import load_dataset, task_record
from video_coder_harness import cuda_cache, tasks


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


# Exercise the real scheduler, pipe, worker process boundary, handover and cleanup.
STUB = r'''
import argparse, hashlib, json, os, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--sample")
p.add_argument("--cache-id")
p.add_argument("--directory", type=Path)
p.add_argument("--dataset-entry", action="store_true")
args = p.parse_args()
d = args.directory
entry = json.loads((d / "input.json").read_text())
assert args.dataset_entry and args.sample == entry["id"]
assert sys.stdin.readline().strip() == "dummy"
cache = Path(__file__).parent / "envs/runtime/cache" / ("cuda-" + args.cache_id)
cache.mkdir()
(cache / "index").write_bytes(b"temporary")
(d / "device").write_text(os.environ["CUDA_VISIBLE_DEVICES"])
if (d.parent / "pause").exists():
    time.sleep(15)
if (d.parent / "fail").exists():
    sys.exit(1)

def save(path, value):
    path.write_text(json.dumps(value))

task_id = entry["task_id"]
t = d / "run/tasks" / task_id
t.mkdir(parents=True)
movie = task_id.encode()
(d / "output.mp4").write_bytes(movie)
save(d / "tasks.json", [dict(id=task_id, prompt=entry["prompt"], first_frame=entry["first_frame"])])
save(d / "timing.json", dict(published=True, trajectory_saved=True, elapsed_seconds=9,
                             includes_preflight=True, preflight_seconds=2))
save(d / "preflight.json", dict(report=dict(ok=True, seconds=2, cuda_cache=dict(source="restored"))))
save(t / "result.json", dict(task_id=task_id, status="accepted", exit_status="Submitted", n_steps=1,
     n_calls=1, n_requests=1, enhancement=dict(n_requests=1, seconds=1, input_tokens=8, output_tokens=4,
     reasoning_tokens=1, visible_output_tokens=3, usage_complete=True),
     execution=dict(video=dict(sha256=hashlib.sha256(movie).hexdigest()))))
response = dict(object="response", usage=dict(input_tokens=12, output_tokens=6,
                output_tokens_details=dict(reasoning_tokens=2)), created_at=1700000051)
save(t / "traj.json", dict(extensions=dict(status="accepted", validation=dict(complete=True),
     input_sha256=entry["input_sha256"]), messages=[response, dict(input_context=[response])]))
'''


class CollectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.inputs = self.base / "inputs"
        self.inputs.mkdir()
        self.manifest = self.base / "list.jsonl"
        self.image = self.base / "image.png"
        Image.new("RGB", (3, 2), "blue").save(self.image)
        self.cache = self.base / "envs/runtime/cache"
        self.cache.mkdir(parents=True)
        stub = self.base / "worker.py"
        stub.write_text(STUB)
        self.enterContext(patch.object(jobs, "ROOT", self.base))
        self.enterContext(patch.object(jobs, "WORKER", stub))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def example(self, name):
        d = self.inputs / name
        d.mkdir()
        (d / "prompt.txt").write_text(f"  文字 {name}\n")
        (d / "first_frame.png").write_bytes(self.image.read_bytes())
        return d

    def rows(self, *names):
        self.manifest.write_text("".join(json.dumps(dict(
            id=n, prompt="Caption " + n, first_frame=self.image.name)) + "\n" for n in names))

    def batch(self, *options, run="offline", cards=1, slots=1):
        args = jobs.args_for(["--run-id", run, "--manifest", str(self.manifest),
                              "--num-gpus", str(cards), "--workers-per-gpu", str(slots),
                              "--startup-interval", "0", *options])
        batch = jobs.Batch(args, jobs.owner_of(self.base))
        batch.mon.mkdir(parents=True, exist_ok=True)
        batch.gpus = ["GPU-" + str(jobs.uuid.UUID(int=i + 1)) for i in range(cards)]
        batch.prepare()
        return batch

    def test_input_modes_and_ranges(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in ([], ["--samples", "01", "--manifest", "x"],
                         ["--manifest", "x", "--dataset-root", "y"], ["--samples", "01", "--offset", "2"],
                         ["--manifest", "x", "--limit", "-1"]):
                with self.assertRaises(SystemExit):
                    jobs.args_for(["--run-id", "test", *args])
        self.rows("a", "b", "c")
        entries = load_dataset(None, self.manifest, offset=1, limit=1)
        self.assertEqual(list(entries), ["b"])
        self.assertEqual(task_record(entries["b"]), dict(
            id="openvid_b", prompt="Caption b", first_frame=str(self.image)))
        self.assertEqual(set(load_dataset(None, self.manifest, ids=["a", "c"])), {"a", "c"})
        for ids in (["a", "a"], ["missing"]):
            with self.assertRaises(ValueError):
                load_dataset(None, self.manifest, ids=ids)

    def test_all_benchmark_inputs_match(self):
        for i in range(1, 9):
            self.example(f"{i:02}")
        entries = load_dataset(self.inputs, None)
        self.assertEqual(list(entries), [f"{i:02}" for i in range(1, 9)])
        for n, entry in entries.items():
            self.assertEqual(task_record(entry), tasks.benchmark_record(n, self.inputs))
        (self.inputs / "01/prompt.txt").write_text("changed")
        with self.assertRaises(ValueError):
            task_record(entries["01"])

    def test_bad_records(self):
        for names in [("a", "a"), ("../out",), ("a b",), ("monitoring",)]:
            self.rows(*names)
            with self.subTest(names=names), self.assertRaises(ValueError):
                load_dataset(None, self.manifest)
        image = self.example("clip") / "first_frame.png"
        image.write_bytes(b"broken")
        with self.assertRaises((ValueError, OSError)):
            load_dataset(self.inputs, None)
        for link in (image.symlink_to, image.hardlink_to):
            image.unlink()
            link(self.image)
            with self.assertRaises(ValueError):
                load_dataset(self.inputs, None)

    def test_compact_batch_status(self):
        self.rows(*(f"scene_{i}" for i in range(1000)))
        b = self.batch()
        status = b.root / "batch_status.json"
        self.assertEqual(len(b.queue), 1000)
        self.assertEqual(len(lines(b.root / "dataset_manifest.jsonl")), 1000)
        self.assertNotIn("samples", jobs.read(status))
        self.assertLess(status.stat().st_size, 2048)
        self.assertFalse((b.root / "scene_999").exists())
        with patch.object(jobs, "write_json", wraps=jobs.write_json) as write:
            b.save(periodic=True)
            write.assert_not_called()

    def test_cpu_groups_and_cache_guards(self):
        for cards in (2, 4, 8):
            with patch.object(jobs.os, "sched_getaffinity", return_value=set(range(100))), \
                 patch("resource_monitor.container", return_value={"cpu_quota_cores": 12 * cards}):
                cpus = jobs.cpu_groups()
            self.assertEqual(len(cpus), 2 * cards)
            self.assertEqual([cpu for group in cpus for cpu in group], list(range(12 * cards)))
        self.rows("clip")
        b = self.batch()
        cache_id = "astra-" + "b" * 32
        (self.cache / ("cuda-" + cache_id)).symlink_to(self.inputs)
        for name in (cache_id, "../other"):
            with self.assertRaises(ValueError):
                b.cleanup_cache(name, None, None)
        self.assertTrue(self.inputs.is_dir())

    async def test_source_changed_after_planning(self):
        self.rows("clip")
        b = self.batch()
        Image.new("RGB", (3, 2), "red").save(self.image)
        self.assertEqual(await b.run(b"dummy", None), 1)
        self.assertEqual(list(b.queue), ["clip"])
        self.assertEqual(b.rows["clip"]["attempt"], 0)
        self.assertFalse(list(b.root.glob("*/attempt-*")))

    async def test_multi_gpu_refill_cache_and_index(self):
        preserved = self.cache / ("cuda-astra-" + "a" * 32)
        preserved.mkdir()
        self.rows(*(f"clip_{i}" for i in range(9)))
        for cards in (2, 4, 8):
            b = self.batch(cards=cards, slots=8 // cards, run=f"g{cards}")
            self.assertEqual(await b.run(b"dummy", None), 0)
            observed = set()
            for n in b.rows:
                row = jobs.read(b.root / n / "status.json")
                d = b.root / row["directory"]
                self.assertTrue(row["handover"])
                self.assertEqual(row["status"], "completed")
                self.assertEqual((d / "device").read_text(), row["gpu"])
                observed.add(row["gpu"])
            self.assertEqual(observed, set(b.gpus))
            self.assertEqual({r["worker"] for r in b.rows.values()}, set(range(8)))
            self.assertEqual(list(self.cache.iterdir()), [preserved])
            index = lines(b.root / "collection_index.jsonl")
            self.assertEqual(len(index), 9)
            self.assertEqual({r["sample_id"] for r in index}, set(b.rows))
            for r in index:
                self.assertTrue((b.root / r["video"]).is_file())
                self.assertTrue((b.root / r["trajectory"]).is_file())

    async def test_handover_failed_then_repair(self):
        self.rows("scene")
        b = self.batch()
        with patch.object(jobs, "handover", side_effect=PermissionError):
            self.assertEqual(await b.run(b"dummy", None), 1)
        self.assertEqual(b.rows["scene"]["status"], "handover_failed")
        resumed = self.batch("--resume")
        self.assertFalse(resumed.queue)
        self.assertEqual(resumed.rows["scene"]["status"], "completed")
        self.assertEqual(len(lines(b.root / "collection_index.jsonl")), 1)

    async def test_retry_reindex_and_detect_changes(self):
        self.rows("clipA", "clipB")
        b = self.batch()
        flag = b.root / "clipB/fail"
        flag.parent.mkdir(mode=0o700)
        flag.touch()
        self.assertEqual(await b.run(b"dummy", None), 1)
        self.assertFalse(self.batch("--resume").queue)
        flag.unlink()
        b = self.batch("--resume", "--retry-failed")
        self.assertEqual(list(b.queue), ["clipB"])
        self.assertEqual(await b.run(b"dummy", None), 0)
        self.assertTrue((b.root / "clipB/attempt-001/device").exists())
        self.assertTrue((b.root / "clipB/attempt-002/output.mp4").exists())
        index = b.root / "collection_index.jsonl"
        index.write_text("truncated")
        self.assertFalse(self.batch("--resume").queue)
        self.assertEqual(len(lines(index)), 2)
        self.rows("clipA", "clipC")
        with self.assertRaises(ValueError):
            self.batch("--resume")
        self.rows("clipA", "clipB")
        for name in ["dataset_manifest.jsonl", "clipA/attempt-001/output.mp4",
                     "clipA/attempt-001/run/tasks/openvid_clipA/traj.json"]:
            path = b.root / name
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.subTest(tampered=name), self.assertRaises(ValueError):
                self.batch("--resume")
            path.write_bytes(data)

    async def test_cancel_and_resume(self):
        self.rows("scene")
        b = self.batch()
        flag = b.root / "scene/pause"
        flag.parent.mkdir(mode=0o700)
        flag.touch()
        task = asyncio.create_task(b.run(b"dummy", None))
        async with asyncio.timeout(8):
            while not (flag.parent / "attempt-001/device").exists():
                await asyncio.sleep(.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(jobs.read(flag.parent / "status.json")["status"], "interrupted")
        flag.unlink()
        b = self.batch("--resume")
        self.assertEqual(await b.run(b"dummy", None), 0)
        self.assertEqual(b.rows["scene"]["attempt"], 2)

    async def test_relay_deadline_stops_before_dispatch(self):
        self.rows("a", "b")
        b = self.batch()
        b.relay_deadline = 0
        self.assertEqual(await b.run(b"dummy", 54321), 1)
        self.assertEqual(len(b.queue), 2)
        self.assertFalse(list(b.root.glob("*/attempt-*")))

    async def test_directory_batch_and_idle_resume(self):
        # Run the entire batch (including monitor and final summary) without GPU or HTTP.
        for n in ("01", "scene-B"):
            self.example(n)
        opts = ["--run-id", "directory", "--dataset-root", str(self.inputs), "--startup-interval", "0"]
        owner = jobs.owner_of(self.base)
        batch = jobs.Batch(jobs.args_for(opts), owner)
        batch.mon.mkdir(parents=True)

        async def fake_gateway(args, relay, key_socket, *, run_batch):
            return await run_batch(b"dummy", None)

        with patch.object(jobs, "devices", return_value=[]), \
             patch.object(jobs.gateway, "relay_directory", return_value=self.base / "unused"), \
             patch.object(jobs.gateway, "job", side_effect=fake_gateway) as auth:
            self.assertEqual(await batch.execute(), 0)
            status = jobs.read(batch.root / "batch_status.json")
            self.assertEqual((status["state"], status["completed"]), ("finished", 2))
            report = jobs.read(batch.mon / "resource_summary.json")
            self.assertEqual(report["rates"]["batch_completion"]["pct"], 100)
            self.assertEqual(report["rates"]["handover"]["numerator"], 2)
            self.assertEqual(report["rates"]["cache_restore"]["numerator"], 2)
            self.assertEqual(report["cache_cleanup_counts"], {"removed": 2})
            self.assertEqual(await jobs.Batch(jobs.args_for(opts + ["--resume"]), owner).execute(), 0)
            auth.assert_awaited_once()
            self.assertEqual(len(lines(batch.root / "collection_index.jsonl")), 2)

    async def test_missing_completed_directory_blocks_resume(self):
        self.rows("clip")
        b = self.batch()
        self.assertEqual(await b.run(b"dummy", None), 0)
        (b.root / "clip").rename(self.base / "moved")
        with self.assertRaises(ValueError):
            self.batch("--resume")

    def test_cuda_cache_uuid_and_legacy_masks(self):
        gpu = "GPU-" + str(jobs.uuid.UUID(int=42))
        with patch.object(cuda_cache.subprocess, "check_output", return_value="8.0, 550.1\n") as query, \
             patch.object(cuda_cache, "digest", return_value="ptx"):
            keys = set()
            for visible in (gpu, "", "0", gpu + ",0"):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible):
                    keys.add(cuda_cache.cache_key())
                command = " ".join(query.call_args.args[0])
                self.assertEqual(gpu in command, visible == gpu)
            self.assertEqual(len(keys), 1)

    def test_generic_generation_uses_internal_preflight_once(self):
        self.rows("abc")
        entry = load_dataset(None, self.manifest)["abc"]
        d = self.base / "abc/attempt-001"
        t = d / "run/tasks/openvid_abc"
        t.mkdir(parents=True)
        jobs.write_json(d / "input.json", entry)
        jobs.write_json(t / "result.json", {"status": "accepted"})
        jobs.write_json(d / "run/manifest.json", {"fingerprint": "ok", "preflight": {"seconds": 3}})
        args = SimpleNamespace(directory=d, sample="abc", dataset_entry=True, relay_port=None)
        batch = SimpleNamespace(read=jobs.read, save=jobs.write_json, load_tasks=tasks.load_tasks,
                                input_hash=tasks.input_hash, start_clock=Mock(), publish=Mock(),
                                finish_clock=lambda d, _: jobs.write_json(d / "timing.json", {}))
        with patch.object(worker.subprocess, "Popen") as popen:
            popen.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(worker.run(batch, args, {}, "dummy"), 0)
            popen.assert_called_once()
            cmd = popen.call_args.args[0]
            self.assertNotIn("--benchmark", cmd)
            self.assertNotIn("--batch-preflight", cmd)
            self.assertEqual(cmd[cmd.index("--workers") + 1], "1")
        batch.publish.assert_called_once()
        self.assertEqual(jobs.read(d / "tasks.json"), [task_record(entry)])
        self.assertTrue(jobs.read(d / "timing.json")["includes_preflight"])
        self.assertEqual(jobs.read(d / "preflight.json")["report"]["seconds"], 3)

    async def test_summary_reads_non_numeric_ids_and_skips_context(self):
        self.rows("abc")
        b = self.batch()
        self.assertEqual(await b.run(b"dummy", None), 0)
        d = b.root / "abc/attempt-001"
        t = d / "run/tasks/openvid_abc"
        for path, stamp in [("enhancement.json", 1700000043), ("run01/01/input/request.json", 1700000047),
                            ("run01/01/output/response.json", 1700000051)]:
            file = t / path
            file.parent.mkdir(parents=True, exist_ok=True)
            jobs.write_json(file, {"attempts": 1})
            os.utime(file, (stamp, stamp))
        (d / "run.log").write_text("HTTP 429\n")
        report = summary.summarize(b.root)
        self.assertEqual(report["completed"], 1)
        self.assertEqual(report["tokens_all_attempts"], dict(input_tokens=20, output_tokens=10,
                                                             reasoning_tokens=3, visible_output_tokens=7))
        self.assertEqual(report["sample_metrics"]["elapsed_seconds"]["p95"], 9)
        rates = report["rate_estimates"]
        self.assertEqual(rates["http_429_log_lines"], 1)
        for window in ("natural_minute", "rolling_60s"):
            self.assertEqual(rates[window]["peak_rpm"], 2)
            self.assertEqual(rates[window]["peak_tpm"], 30)

    def test_split_gpu_telemetry(self):
        (self.base / "cpu_memory_usage.csv").write_text(
            "session,tick,status,interval_seconds,active_workers,blender_processes\ns,1,ok,1,3,3\n")
        (self.base / "gpu_usage.csv").write_text(
            "session,tick,status,gpu_uuid,gpu_util_pct\ns,1,ok,g0,30\ns,1,ok,g1,90\n")
        (self.base / "worker_usage.csv").write_text(
            "session,tick,status,gpu_uuid,worker_id,stage,blender_processes\n"
            "s,1,ok,g0,0,preview,1\ns,1,ok,g1,1,final,1\ns,1,ok,g1,2,final,1\n")
        telemetry = summary.telemetry(self.base)
        self.assertEqual(telemetry["by_gpu"]["g0"]["metrics"]["gpu_util_pct"]["mean"], 30)
        self.assertEqual(telemetry["by_gpu"]["g1"]["metrics"]["gpu_util_pct"]["mean"], 90)
        self.assertEqual(telemetry["by_gpu"]["g1"]["overlap"]["max_final_workers"], 2)
        self.assertEqual(telemetry["overlap"]["preview_final_seconds"], 1)


if __name__ == "__main__":
    unittest.main()
