"""Summarize a parallel Astra batch offline, including retries and incomplete telemetry."""
import argparse
from array import array
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


METRICS = {
    "cpu_cores": "CPU 核数", "cpu_quota_pct": "CPU 配额使用率 (%)",
    "memory_mib": "容器内存 (MiB)", "active_workers": "活跃 worker",
    "blender_processes": "Blender 进程数", "gpu_util_pct": "GPU 利用率 (%)",
    "memory_used_mib": "显存 (MiB)", "memory_util_pct": "显存读写活跃度 (%)",
    "power_w": "功耗 (W)", "temperature_c": "温度 (°C)", "compute_processes": "GPU 计算进程数",
}
TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens", "visible_output_tokens")
COUNTERS = ("periods", "throttled_periods", "throttled_seconds", "oom", "oom_kill")


def load(path):
    try:
        if path.resolve() == path and path.is_file():
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                return obj
    except (OSError, ValueError, RuntimeError):
        pass
    return {}


def number(value):
    try:
        n = float(value)
        if math.isfinite(n):
            return n
    except (ValueError, TypeError):
        pass


def ratio(n, d):
    return round(n / d, 5) if n is not None and d and d > 0 else None


def stats(values):
    ordered = sorted(values)
    n = len(ordered)

    def percentile(p):
        i = (n - 1) * p
        a, b = ordered[int(i)], ordered[math.ceil(i)]
        return round(a + (b - a) * (i - int(i)), 3)

    return dict(count=n, mean=ratio(sum(ordered), n), p50=percentile(.50) if n else None,
                p95=percentile(.95) if n else None, max=ordered[-1] if n else None)


def rows(path):
    if path.is_file() and path.resolve() == path:
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                if row.get("session") and (row.get("tick") or "").isdigit() and row.get("status"):
                    yield row


GPU_FIELDS = ("gpu_util_pct", "memory_used_mib", "memory_util_pct", "power_w", "temperature_c", "compute_processes")
SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def tick_reader(path):
    """Stream one monitor CSV against CPU ticks. Ignore stale rows left by an interrupted writer."""
    stream = iter(rows(path))
    current = next(stream, None)
    seen = set()

    def take(cpu):
        nonlocal current
        seen.add(cpu["session"])
        records = []
        while current:
            if current["session"] == cpu["session"]:
                if int(current["tick"]) > int(cpu["tick"]):
                    break
                if current["tick"] == cpu["tick"]:
                    records.append(current)
            elif current["session"] not in seen and current.get("timestamp_utc", "") >= cpu.get("timestamp_utc", ""):
                break
            current = next(stream, None)
        return records
    return take


class Concurrency:
    def __init__(self):
        self.groups = defaultdict(Counter)
        self.time = Counter()
        self.peaks = Counter()

    def add(self, dt, count, workers, cards, cpu=None):
        group = self.groups[str(count) if count is not None else "unknown"]
        if dt is not None:
            group["seconds"] += dt
        for row in cards:
            util, used = row.get("gpu_util_pct"), row.get("memory_used_mib")
            if util is not None:
                group["gpu"] += util
                group["gpu_count"] += 1
            if used is not None:
                group["vram"] = max(group["vram"], used)
        if cpu:
            if cpu.get("cpu_cores") is not None:
                group["cpu"] += cpu["cpu_cores"]
                group["cpu_count"] += 1
            if cpu.get("memory_mib") is not None:
                group["ram"] = max(group["ram"], cpu["memory_mib"])
        if workers is None or dt is None:
            return
        phases = Counter(w["stage"] for w in workers if w["blender_processes"] == "1")
        self.time["observed_seconds"] += dt
        for stage in ("preview", "final"):
            self.peaks["max_" + stage + "_workers"] = max(self.peaks["max_" + stage + "_workers"], phases[stage])
            self.time[stage + "_seconds"] += dt if phases[stage] else 0
            self.time[stage + "_overlap_seconds"] += dt if phases[stage] >= 2 else 0
        self.time["preview_final_seconds"] += dt if phases["preview"] and phases["final"] else 0

    def report(self):
        by_count = {n: dict(seconds=round(g["seconds"], 3) if "seconds" in g else None,
                            cpu_cores_mean=ratio(g["cpu"], g["cpu_count"]),
                            gpu_util_pct_mean=ratio(g["gpu"], g["gpu_count"]),
                            memory_used_mib_max=g.get("vram"), memory_mib_max=g.get("ram"))
                    for n, g in self.groups.items()}
        overlap = {k: round(v, 3) for k, v in self.time.items()} | dict(self.peaks)
        return dict(by_blender_count=by_count, overlap=overlap)


def telemetry(directory):
    gpu_rows = tick_reader(directory / "gpu_usage.csv")
    worker_rows = tick_reader(directory / "worker_usage.csv")
    series = {key: array("d") for key in METRICS}
    per_gpu = defaultdict(lambda: {k: array("d") for k in GPU_FIELDS})
    overall, groups = Concurrency(), defaultdict(Concurrency)
    counters, limits, missing = {}, {}, Counter()
    previous = {}
    ticks = 0
    observed_minutes = set()
    for row in rows(directory / "cpu_memory_usage.csv"):
        if previous.get("session") != row["session"]:
            previous = {}
        elif int(previous["tick"]) >= int(row["tick"]):
            missing["duplicate_tick"] += 1
            continue
        ticks += 1
        if stamp := row.get('timestamp_utc'):
            try:
                observed_minutes.add(int(datetime.fromisoformat(stamp).timestamp() // 60) * 60)
            except (ValueError, OverflowError, OSError):
                missing['bad_timestamp'] += 1
        for key in COUNTERS:
            new, old = number(row.get(key)), number(previous.get(key))
            if new is not None and old is not None and new >= old:
                counters[key] = counters.get(key, 0) + new - old
        previous = row
        for key in ("memory_peak_mib", "memory_limit_mib", "cpu_quota_cores"):
            value = number(row.get(key))
            if value is not None:
                limits[key] = max(value, limits.get(key, 0))
        dt = number(row.get("interval_seconds"))
        cpu = {k: number(row[k]) for k in METRICS.keys() & row.keys()}
        for key, value in cpu.items():
            if value is not None:
                series[key].append(value)
        if row["status"] != "ok":
            missing["container_" + row["status"]] += 1
        workers = worker_rows(row)
        active = cpu.get("active_workers")
        valid = (active == len(workers) == len({w.get("worker_id") for w in workers})
                 and all(w["status"] == "ok" and w.get("blender_processes") in ("0", "1")
                         and (w["blender_processes"] == "0" or w.get("stage") in ("preview", "final", "preflight"))
                         for w in workers)
                 and sum(int(w["blender_processes"]) for w in workers) == cpu.get("blender_processes"))
        if not valid:
            missing["incomplete_worker_tick"] += 1
        devices = {}
        for card in gpu_rows(row):
            if card["status"] != "ok":
                missing["gpu_" + card["status"]] += 1
            uid = card.get("gpu_uuid")
            if not uid or uid in devices:
                continue
            metrics = per_gpu[uid]
            devices[uid] = {k: number(card.get(k)) for k in GPU_FIELDS}
            for key, value in devices[uid].items():
                if value is not None:
                    metrics[key].append(value)
        missing["no_gpu_rows"] += not devices
        overall.add(dt, row.get("blender_processes") or None, workers if valid else None, devices.values(), cpu)
        by_device = defaultdict(list)
        if valid:
            for w in workers:
                if w.get("gpu_uuid"):
                    by_device[w["gpu_uuid"]].append(w)
        for uid in devices.keys() | by_device.keys():
            assigned = by_device[uid] if valid and all(w.get("gpu_uuid") for w in workers) else None
            count = sum(int(w["blender_processes"]) for w in assigned) if assigned is not None else None
            groups[uid].add(dt, count, assigned, [devices.get(uid, {})])
    by_gpu = {uid: dict(metrics={k: stats(v) for k, v in per_gpu[uid].items()}, **group.report())
              for uid, group in groups.items()}
    # Pool per-card values one metric at a time. Never retain a second full copy of GPU rows.
    pooled = {k: stats(v) for k, v in series.items() if k not in GPU_FIELDS}
    for key in GPU_FIELDS:
        pooled[key] = stats(value for card in per_gpu.values() for value in card[key])
    return dict(ticks=ticks, metrics=pooled, by_gpu=by_gpu, observed_minutes=sorted(observed_minutes),
                **overall.report(), sample_warnings=dict(missing),
                cgroup={**limits, **{k: counters.get(k) for k in COUNTERS}})


def known_sum(values):
    valid = [v for v in values if v is not None]
    return sum(valid) if valid else None


HTTP_429 = re.compile(r"(?i)\b(?:HTTP(?:/\d(?:\.\d)?)?|status(?:[_ ]code)?|error code)\W{1,8}429\b|\b429\s+Too Many Requests\b")
RETRY = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[,.]\d+).*?\bRetrying .*? in ([\d.]+) seconds?\b")


def mtime(path):
    try:
        if path.resolve() == path and path.is_file():
            return path.stat().st_mtime
    except (OSError, RuntimeError):
        pass


def token_total(usage):
    if usage and usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
        return usage["input_tokens"] + usage["output_tokens"]


class Rates:
    """Request-file times are estimates. Never assign a response twice, even after a retry."""
    def __init__(self):
        self.starts, self.responses = [], []
        self.fallback_timestamps = self.known_usage = 0
        self.requests = self.logs = self.attempts = self.http429 = self.rate_errors = 0

    def retry_times(self, path):
        parsed = []
        try:
            if path.is_file() and path.resolve() == path:
                with path.open(encoding="utf-8", errors="replace") as f:
                    for line in f:
                        self.http429 += bool(HTTP_429.search(line))
                        self.rate_errors += "RateLimitError" in line
                        match = RETRY.search(line)
                        if match:
                            try:
                                dt = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc)
                                parsed.append(dt.timestamp() + float(match[2]))
                            except ValueError:
                                pass
                self.logs += 1
        except OSError:
            pass
        return parsed

    def record(self, task, enhance, result, trajectory):
        self.attempts += 1
        retries = self.retry_times(task.parents[2] / "run.log")
        end = mtime(task / "enhancement.json")
        elapsed = number(enhance.get("seconds"))
        enhanced = enhance.get("n_requests") or 0
        self.requests += enhanced
        if enhanced and end is not None and elapsed is not None and elapsed >= 0:
            self.starts.append((end - elapsed, 1))
        if (tokens := token_total(enhance)) is not None:
            self.known_usage += 1
            if end is not None:
                self.responses.append((end, tokens))
        turns = [m for m in trajectory.get("messages") or []
                 if m.get("object") == "response" or (m.get("extra") or {}).get("interrupt_type") == "FormatError"]
        log = task / "run01"
        for i, msg in enumerate(turns, 1):
            tokens = token_total(msg.get("usage"))
            if tokens is None or msg.get("object") != "response":
                continue
            self.known_usage += 1
            ts = number((msg.get("extra") or {}).get("timestamp"))
            if ts is None:
                ts = mtime(log / f"{i:02d}" / "output/response.json")
                self.fallback_timestamps += ts is not None
            if ts is not None:
                self.responses.append((ts, tokens))
        # No need to read response files if every logical call has exactly one request.
        requests, calls = result.get("n_requests"), result.get("n_calls")
        one_each = requests is not None and requests == calls == len(turns)
        observed = 0
        if log.is_dir() and log.resolve() == log:
            for path in log.iterdir():
                if not path.name.isdigit() or path.is_symlink() or not path.is_dir():
                    continue
                start = mtime(path / "input/request.json")
                output = path / "output/response.json"
                n = 1 if one_each else (load(output).get("attempts") or int(start is not None))
                observed += n
                if not n or start is None:
                    continue
                self.starts.append((start, 1))
                if n > 1:
                    end = mtime(output)
                    extra = [t for t in retries if end is not None and start < t <= end]
                    if len(extra) == n - 1:
                        self.starts.extend((t, 1) for t in extra)
        self.requests += max(observed, requests or 0, len(turns))

    def report(self, rpm_limit, tpm_limit, observed_minutes):
        natural, rolling = {}, {}
        minutes = defaultdict(dict)
        for name, events, limit in (("rpm", self.starts, rpm_limit), ("tpm", self.responses, tpm_limit)):
            events.sort()
            left = window = 0
            peak = when = None
            for ts, count in events:
                minute = minutes[int(ts // 60) * 60]
                minute[name] = minute.get(name, 0) + count
                if name == 'tpm':
                    minute['responses_with_usage'] = minute.get('responses_with_usage', 0) + 1
                window += count
                while events[left][0] <= ts - 60:
                    window -= events[left][1]
                    left += 1
                if peak is None or window > peak:
                    peak, when = window, ts
            best, first = max(((r[name], -t) for t, r in minutes.items() if name in r), default=(None, None))
            for table, value, timestamp in ((natural, best, -first if first is not None else None),
                                            (rolling, peak, when)):
                table["peak_" + name] = value
                table[name + "_time_utc"] = utc(timestamp)
                table[name + "_pct"] = ratio(100 * value, limit) if value is not None else None
        for t in observed_minutes:
            minutes[t]["monitor_observed"] = True
        return dict(requests=self.requests, timed_requests=len(self.starts), requests_with_tokens=self.known_usage,
                    timed_usage=len(self.responses), output_mtime_fallbacks=self.fallback_timestamps,
                    attempts=self.attempts, readable_logs=self.logs, http_429_log_lines=self.http429 if self.logs else None,
                    rate_limit_error_log_lines=self.rate_errors if self.logs else None,
                    reference_limits=dict(rpm=rpm_limit, tpm=tpm_limit),
                    natural_minute=natural, rolling_60s=rolling,
                    minutes=[dict(start_utc=utc(t), rpm=v.get("rpm"), tpm=v.get("tpm"),
                                  responses_with_usage=v.get("responses_with_usage"),
                                  monitor_observed=v.get("monitor_observed", False))
                             for t, v in sorted(minutes.items())])


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat() if ts is not None else None


def attempt(folder, sample, rates=None):
    task = folder / "run/tasks" / ("openvid_" + sample)
    result, trajectory = load(task / "result.json"), load(task / "traj.json")
    timing = load(folder / "timing.json")
    enhance = result.get("enhancement") or {}
    if rates is not None:
        rates.record(task, enhance, result, trajectory)
    messages = trajectory.get("messages") or []
    responses = [m.get("usage") or {} for m in messages if m.get("object") == "response"]
    # Count the enhancement exactly once. Do not traverse repeated input_context histories.
    usage = [enhance]
    for response in responses:
        output = response.get("output_tokens")
        reasoning = (response.get("output_tokens_details") or {}).get("reasoning_tokens")
        visible = output - reasoning if output is not None and reasoning is not None else None
        usage.append(dict(input_tokens=response.get("input_tokens"), output_tokens=output,
                          reasoning_tokens=reasoning, visible_output_tokens=visible))
    complete = (bool(enhance.get("usage_complete")) and result.get("n_requests") == len(responses)
                and all(u.get(k) is not None for u in usage for k in TOKENS))
    previews = (trajectory.get("extensions") or {}).get("previews")
    renders = timing.get("renders")
    preflight = load(folder / "preflight.json").get("report") or {}
    if not preflight:
        preflight = load(folder / "run/manifest.json").get("preflight") or {}
    cache = preflight.get("cuda_cache") or {}
    requests, calls, enhanced = result.get("n_requests"), result.get("n_calls"), enhance.get("n_requests")
    retries = None
    if None not in (requests, calls, enhanced):
        retries = max(0, requests - calls) + max(0, enhanced - 1)
    return dict(directory=folder.name, elapsed_seconds=timing.get("elapsed_seconds"), api_retries=retries,
                exit_status=result.get("exit_status"), result_status=result.get("status"),
                preflight_seconds=timing.get("preflight_seconds"), includes_preflight=timing.get("includes_preflight"),
                preflight_render_seconds=preflight.get("seconds"), preflight_ok=preflight.get("ok"),
                cache_source=cache.get("source"), cache_warning=bool(cache.get("warning")) if cache else None,
                enhancement_tokens={k: enhance.get(k) for k in TOKENS},
                agent_tokens={k: known_sum(u.get(k) for u in usage[1:]) for k in TOKENS},
                preflight_fallback=int(bool(preflight.get("gpu_fallback"))) if preflight else None,
                rounds=result.get("n_steps"), previews=len(previews) if isinstance(previews, list) else None,
                gpu_fallbacks=sum(bool(r.get("warning")) for r in renders) if renders is not None else None,
                usage_complete=complete, **{k: known_sum(u.get(k) for u in usage) for k in TOKENS})


def sample_record(root, sample, record, rates=None):
    parent = root / sample
    folders = []
    if parent.is_dir() and parent.resolve() == parent:
        folders = sorted((p for p in parent.iterdir() if re.fullmatch(r"attempt-\d+", p.name)
                          and p.is_dir() and not p.is_symlink()), key=lambda p: int(p.name[8:]))
    attempts = [attempt(p, sample, rates) for p in folders]
    if not record and not attempts:
        record = dict(status="pending")
    latest = next((a for a in attempts if f"{sample}/{a['directory']}" == record.get("directory")), {})
    count = max(record.get("attempt") or 0, len(attempts))
    fields = (*TOKENS, "elapsed_seconds", "gpu_fallbacks", "preflight_fallback", "api_retries")
    return dict(sample=sample, status=record.get("status", "unknown"), handover=record.get("handover"),
                cache_cleanup=record.get("cache_cleanup"),
                worker=record.get("worker"), gpu=record.get("gpu"),
                retries=max(0, count - 1), attempts=attempts, latest=latest,
                usage_complete=count == len(attempts) and all(a["usage_complete"] for a in attempts),
                totals={k: known_sum(a[k] for a in attempts) for k in fields})


def records(root, config, status, warnings):
    if "dataset_sha256" not in config:
        states = status.get("samples", {})
        for sample in dict.fromkeys([*config.get("samples", []), *states]):
            if SAMPLE_ID.fullmatch(sample):
                yield sample, states.get(sample, {})
        return
    manifest = root / "dataset_manifest.jsonl"
    seen = set()
    if manifest.is_file() and manifest.resolve() == manifest:
        with manifest.open(encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    sample = item["id"]
                    if (not SAMPLE_ID.fullmatch(sample) or sample in seen
                            or item["task_id"] != "openvid_" + sample):
                        raise ValueError
                except (KeyError, TypeError, ValueError):
                    warnings["invalid_or_duplicate_record"] += 1
                    continue
                seen.add(sample)
                path = root / sample / "status.json"
                state = load(path)
                if path.exists() and not state:
                    warnings["unreadable_state"] += 1
                    state = dict(status="unknown")
                yield sample, state
    else:
        warnings["missing_manifest"] += 1
    if config.get("count") != len(seen):
        warnings["count_mismatch"] += 1


def rate_table(samples, attempts):
    # A retry may move to another device. Credit a sample only to its last successful assignment.
    terminal = [s for s in samples if s["status"] in ("completed", "failed", "handover_failed")]
    completed = sum(s["status"] == "completed" for s in terminal)
    started = [s for s in samples if s["attempts"] or s["retries"] or s["status"] not in ("pending", "unknown")]
    handovers = [s for s in terminal if isinstance(s["handover"], bool)]
    known = [a for a in attempts if a["cache_source"]]

    def share(n, d):
        return dict(numerator=n, denominator=d, pct=ratio(100 * n, d))

    return dict(completion=share(completed, len(terminal)), batch_completion=share(completed, len(samples)),
                sample_rerun=share(sum(s["retries"] > 0 for s in started), len(started)),
                cache_restore=share(sum(a["cache_source"] == "restored" for a in known), len(known)),
                handover=share(sum(s["handover"] for s in handovers), len(handovers)))


def summarize(root, *, rpm_limit=1000, tpm_limit=20_000_000):
    root = root.absolute()
    config, status = load(root / "batch_config.json"), load(root / "batch_status.json")
    rates, warnings = Rates(), Counter()
    samples = [sample_record(root, s, record, rates) for s, record in records(root, config, status, warnings)]
    counts = Counter(r["status"] for r in samples)
    attempts = [a for s in samples for a in s["attempts"]]
    handovers = Counter({True: 0, False: 0, None: 0})
    handovers.update(s["handover"] for s in samples if s["status"] != "pending")
    failures = Counter((s["latest"].get("exit_status") if s["status"] == "failed" else None) or s["status"]
                       for s in samples if s["status"] in ("failed", "handover_failed", "interrupted"))
    metrics = {k: stats(a[k] for a in attempts if a[k] is not None)
               for k in ("elapsed_seconds", "preflight_seconds", "preflight_render_seconds", "rounds", "previews", *TOKENS)}
    incomplete = sum(not a["usage_complete"] for a in attempts)
    if incomplete:
        warnings["incomplete_attempt_usage"] = incomplete
    seconds, hours = number(status.get("elapsed_seconds")), number(status.get("gpu_hours"))
    completed = counts["completed"]
    totals = {k: known_sum(r["totals"][k] for r in samples) for k in TOKENS}
    phases = {p: {k: known_sum(a[p][k] for a in attempts) for k in TOKENS}
              for p in ("enhancement_tokens", "agent_tokens")}
    telem = telemetry(root / "monitoring")
    per_gpu = Counter(s["gpu"] or "unknown" for s in samples if s["status"] == "completed")
    for uid, data in telem["by_gpu"].items():
        data["completed"] = per_gpu[uid]
        per_gpu.setdefault(uid, 0)
    estimates = rates.report(rpm_limit, tpm_limit, telem.pop("observed_minutes"))
    return dict(run_id=config.get("run_id", root.name), state=status.get("state"),
                num_gpus=config.get("num_gpus"), workers_per_gpu=config.get("workers_per_gpu"),
                elapsed_seconds=seconds, gpu_hours=hours, status_counts=dict(counts),
                completed=completed, failed=counts["failed"] + counts["handover_failed"],
                completed_per_hour=ratio(3600 * completed, seconds), completed_per_gpu_hour=ratio(completed, hours),
                tokens_all_attempts=totals, tokens_per_completed={k: ratio(v, completed) for k, v in totals.items()},
                usage_complete=bool(attempts) and not warnings and all(s["usage_complete"] for s in samples),
                sample_metrics=metrics, failure_reasons=dict(failures), data_warnings=dict(warnings),
                completed_by_gpu=dict(per_gpu), rates=rate_table(samples, attempts),
                attempt_results=dict(Counter(a["result_status"] or "unknown" for a in attempts)),
                cache_sources=dict(Counter(a["cache_source"] or "unknown" for a in attempts)),
                preflight_counts=dict(Counter(fmt(a["preflight_ok"]) for a in attempts)),
                cache_warnings=known_sum(a["cache_warning"] for a in attempts),
                handover_counts=dict(confirmed=handovers[True], unconfirmed=handovers[False], unknown=handovers[None]),
                cache_cleanup_counts=dict(Counter(s["cache_cleanup"] or "unknown" for s in samples
                                                   if s["status"] != "pending")),
                rate_estimates=estimates, samples=samples, **phases, **telem)


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    return f"{v:.5f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def markdown(data):
    def row(*values):
        return "| " + " | ".join(map(fmt, values)) + " |"

    d = data
    c = d["cgroup"]
    lines = [
        f"# Astra 资源报告 · {d['run_id']}", "",
        f"状态 {fmt(d['state'])}，GPU {fmt(d['num_gpus'])} 张，每张 {fmt(d['workers_per_gpu'])} 个 worker。"
        f"成功 {d['completed']} 例，失败（含交接失败）{d['failed']} 例。",
        " · ".join(f"{k} {v}" for k, v in sorted(d["status_counts"].items())), "",
        f"用时 {fmt(d['elapsed_seconds'])} 秒，共 {fmt(d['gpu_hours'])} GPU 小时。"
        f"每小时完成 {fmt(d['completed_per_hour'])} 例，每申请 GPU 小时完成 {fmt(d['completed_per_gpu_hour'])} 例。", "",
        "仅 completed 计入有效吞吐。GPU 小时按申请卡数计算，含等待与 CPU 回退。均摊量使用所有尝试（含失败、重试）的已记录用量除以成功样例数。"
        "用量包含增强和编程，输出包含推理。— 表示缺失或不可计算。", "",
        "| Token | 输入 | 输出 | 推理 | 可见输出 |", "|---|---:|---:|---:|---:|",
        row("增强", *(d["enhancement_tokens"][k] for k in TOKENS)),
        row("编程", *(d["agent_tokens"][k] for k in TOKENS)),
        row("全部尝试", *(d["tokens_all_attempts"][k] for k in TOKENS)),
        row("每个成功样例", *(d["tokens_per_completed"][k] for k in TOKENS)), "",
        "已记录的用量完整。" if d["usage_complete"] else "有请求用量缺失，合计与均摊仅表示已记录部分。", "",
        "## 逐样例", "",
        "轮数、预览和单次耗时取当前尝试。总耗时、回退次数和累计可见输出汇总该样例历次已记录尝试。"
        "重跑按样例尝试次数计算。请求重试按增强和编程额外请求计。回退按预检与预览/最终渲染分别统计。", "",
        "| 样例 | 状态 | 交接 | 重跑 | 请求重试 | 秒 | 轮数 | 预览 | 可见输出 | 总秒数 | 预检回退 | 渲染回退 | 累计可见输出 | 用量完整 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in d["samples"]:
        a, t = s["latest"], s["totals"]
        lines.append(row(s["sample"], s["status"], s["handover"], s["retries"], t["api_retries"],
                         a.get("elapsed_seconds"),
                         a.get("rounds"), a.get("previews"), a.get("visible_output_tokens"), t["elapsed_seconds"],
                         t["preflight_fallback"], t["gpu_fallbacks"], t["visible_output_tokens"], s["usage_complete"] if s["attempts"] else None))
    lines += ["", "## 资源采样", "",
              f"共 {d['ticks']} 个采样点。各项只统计有效值，GPU 指标按单卡观测汇总，"
              "内存与显存的最大值取采样值。Blender 数量按活跃 worker 进程树中的 run_bpy.py 实测，含预检。", "",
              "| 指标 | 有效数 | 均值 | P50 | P95 | 最高 |", "|---|---:|---:|---:|---:|---:|"]
    for key, name in METRICS.items():
        lines.append(row(name, *(d["metrics"][key][k] for k in ("count", "mean", "p50", "p95", "max"))))
    warnings = [f"{k} {v}" for k, v in d["sample_warnings"].items() if v]
    if warnings:
        lines += ["", "缺失或部分缺失的采样行　" + " · ".join(warnings)]
    lines += ["", f"容器 CPU 配额 {fmt(c.get('cpu_quota_cores'))} 核，内存上限 {fmt(c.get('memory_limit_mib'))} MiB，"
              f"内核报告峰值 {fmt(c.get('memory_peak_mib'))} MiB。监控期间 "
              f"{fmt(c['periods'])} 个周期中 {fmt(c['throttled_periods'])} 个发生 CPU 限流，"
              f"限流时间共 {fmt(c['throttled_seconds'])} 秒，OOM {fmt(c['oom'])} 次，"
              f"OOM kill {fmt(c['oom_kill'])} 次。", "", "## 按并发 Blender 进程数分组", "",
              "时长按相邻采样间隔估计，不跨监控重启累加间隔。unknown 表示无法读取进程树。", "",
              "| 进程数 | 估计秒数 | 平均 GPU (%) | 平均 CPU 核数 | 单卡显存峰值 (MiB) | 内存峰值 (MiB) |",
              "|---|---:|---:|---:|---:|---:|"]
    for n, g in sorted(d["by_blender_count"].items()):
        lines.append(row(n, g["seconds"], g["gpu_util_pct_mean"], g["cpu_cores_mean"],
                         g["memory_used_mib_max"], g["memory_mib_max"]))
    rates = d["rate_estimates"]
    lines += ["", "## 网关用量估算", "",
              f"已知 {rates['requests']} 次请求，其中 {rates['timed_requests']} 次有时间估计，"
              f"{rates['requests_with_tokens']} 次有用量，"
              f"{rates['timed_usage']} 次能按响应时间归组，含 {rates['output_mtime_fallbacks']} 次采用输出文件时间。读取 {rates['readable_logs']}/{rates['attempts']} "
              f"份生成日志，显式 HTTP 429 命中 {fmt(rates['http_429_log_lines'])} 行，"
              f"RateLimitError 命中 {fmt(rates['rate_limit_error_log_lines'])} 行。日志行数不能等同于请求数。", "",
              f"参考额度为 RPM {rates['reference_limits']['rpm']:,} 和 TPM {rates['reference_limits']['tpm']:,}，"
              "可按项目替换。占比只计算本批观测值，其他共享流量和实际剩余额度未知。", "",
              "| 窗口 | RPM 峰值 | 占比 (%) | 时间 (UTC) | TPM 峰值 | 占比 (%) | 时间 (UTC) |",
              "|---|---:|---:|---|---:|---:|---|"]
    for key, label in (("natural_minute", "自然分钟"), ("rolling_60s", "滚动 60 秒")):
        r = rates[key]
        lines.append(row(label, r["peak_rpm"], r["rpm_pct"], r["rpm_time_utc"], r["peak_tpm"], r["tpm_pct"], r["tpm_time_utc"]))
    lines += ["", "RPM 以请求时间归组，增强取快照修改时间减增强用时，编程取首次请求文件的修改时间。"
              "重试只补能与该轮配对的日志时间和等待秒数。"
              "TPM 以响应时间归组，增强取快照修改时间，编程取轨迹时间戳，缺失时取输出文件的修改时间。"
              "TPM 包含输入和完整输出。"
              "自然分钟显示分钟起点，滚动窗口左开右闭并显示终点。缺失时间、失败用量和文件迁移均可能影响估算。", "",
              "## 尝试与交接", ""]
    lines += ["终态包括 completed、failed、handover_failed。按卡完成量归到当前成功尝试，重跑不重复计入。", "",
              "| 指标 | 分子 | 分母 | 比例 (%) | 分母口径 |", "|---|---:|---:|---:|---|"]
    for key, label, denominator in (
            ("completion", "终态完成率", "终态样例"),
            ("batch_completion", "全批完成率", "清单全部有效样例"),
            ("sample_rerun", "至少重跑一次的比例", "已尝试样例"),
            ("cache_restore", "CUDA 快照恢复率", "缓存来源有记录的预检（含重跑）"),
            ("handover", "交接成功率", "交接结果有记录的终态样例")):
        record = d["rates"][key]
        lines.append(row(label, record["numerator"], record["denominator"], record["pct"], denominator))
    lines.append("")
    for key, label in (("completed_by_gpu", "按 GPU 完成的样例数"), ("attempt_results", "全部尝试结果"),
                       ("failure_reasons", "当前失败或中断"), ("handover_counts", "交接（不含待启动）"),
                       ("cache_sources", "CUDA 缓存来源"), ("preflight_counts", "预检通过"),
                       ("cache_cleanup_counts", "当前尝试缓存清理"),
                       ("data_warnings", "统计缺失")):
        lines.append(f"- {label}　" + (" · ".join(f"{k} {v}" for k, v in d[key].items()) or "—"))
    lines += ["", "以下分布统计全部已保存尝试。预检计时取 timing.json，另列预检报告中的渲染耗时，二者不相加。"
              "旧版计时不含预检，逐次口径见 JSON 的 includes_preflight。", "",
              "| 指标 | 有效数 | 均值 | P50 | P95 | 最高 |", "|---|---:|---:|---:|---:|---:|"]
    for key, values in d["sample_metrics"].items():
        lines.append(row(key, *(values[k] for k in ("count", "mean", "p50", "p95", "max"))))
    lines += ["", "## 单卡和阶段重叠", "",
              "按采样时实际运行的 Blender 进程与 worker 阶段估计。重叠指同一范围内至少两路预览、"
              "至少两路终渲或预览和终渲并存。进程存在不代表持续使用 GPU。", "",
              "| 范围 | 观测秒数 | 最多预览 | 最多终渲 | 预览重叠秒 | 终渲重叠秒 | 预览与终渲重叠秒 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for uid, data in [("全部", d), *sorted(d["by_gpu"].items())]:
        lines.append(row(uid, *(data["overlap"].get(k) for k in (
            "observed_seconds", "max_preview_workers", "max_final_workers", "preview_overlap_seconds",
            "final_overlap_seconds", "preview_final_seconds"))))
    if d["by_gpu"]:
        lines += ["", "| GPU | Blender 进程数 | 估计秒数 | 平均 GPU (%) | 显存峰值 (MiB) |",
                  "|---|---:|---:|---:|---:|"]
        for uid, data in sorted(d["by_gpu"].items()):
            for n, g in sorted(data["by_blender_count"].items()):
                lines.append(row(uid, n, g["seconds"], g["gpu_util_pct_mean"], g["memory_used_mib_max"]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path)
    parser.add_argument("--rpm-limit", type=int, default=1000)
    parser.add_argument("--tpm-limit", type=int, default=20_000_000)
    args = parser.parse_args()
    if args.rpm_limit <= 0 or args.tpm_limit <= 0:
        parser.error("Expected positive reference limits")
    directory = args.batch_dir / "monitoring"
    if not directory.is_absolute() or not directory.is_dir() or directory.resolve() != directory:
        parser.error("Expected an existing, absolute batch monitoring directory without symlinks")
    data = summarize(args.batch_dir, rpm_limit=args.rpm_limit, tpm_limit=args.tpm_limit)
    for suffix in (".json", ".md"):
        with NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as f:
            if suffix == ".json":
                json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write("\n")
            else:
                f.write(markdown(data))
        Path(f.name).replace(directory / ("resource_summary" + suffix))


if __name__ == "__main__":
    main()
