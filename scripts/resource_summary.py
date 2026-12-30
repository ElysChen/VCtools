"""Summarize a parallel Astra batch offline, including retries and incomplete telemetry."""
import argparse
from array import array
from collections import Counter, defaultdict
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


def telemetry(directory):
    # Join only the current CPU tick with its GPU rows. A restart has a new session ID.
    gpu = iter(rows(directory / "gpu_usage.csv"))
    current = next(gpu, None)
    series = {key: array("d") for key in METRICS}
    groups = defaultdict(lambda: defaultdict(lambda: array("d")))
    counters, limits, missing = {}, {}, Counter()
    previous = {}
    ticks = 0
    for cpu in rows(directory / "cpu_memory_usage.csv"):
        ticks += 1
        if previous.get("session") != cpu["session"]:
            while current and current["session"] == previous.get("session"):
                current = next(gpu, None)
            previous = {}
        for key in COUNTERS:
            new, old = number(cpu.get(key)), number(previous.get(key))
            if new is not None and old is not None and new >= old:
                counters[key] = counters.get(key, 0) + new - old
        previous = cpu
        for key in ("memory_peak_mib", "memory_limit_mib", "cpu_quota_cores"):
            value = number(cpu.get(key))
            if value is not None:
                limits[key] = max(value, limits.get(key, 0))
        devices = []
        # A lost final CPU row must not block GPU samples from later sessions.
        while current and current["session"] == cpu["session"] and int(current["tick"]) < int(cpu["tick"]):
            current = next(gpu, None)
        while current and (current["session"], current["tick"]) == (cpu["session"], cpu["tick"]):
            devices.append(current)
            current = next(gpu, None)
        group = groups[cpu.get("blender_processes") or "unknown"]
        group["seconds"].append(number(cpu.get("interval_seconds")) or 0)
        missing["no_gpu_rows"] += not devices
        for row in [cpu, *devices]:
            if row["status"] != "ok":
                kind = "gpu" if "gpu_uuid" in row else "container"
                missing[kind + "_" + row["status"]] += 1
            for key in METRICS.keys() & row.keys():
                value = number(row[key])
                if value is not None:
                    series[key].append(value)
                    if key in ("cpu_cores", "gpu_util_pct", "memory_used_mib", "memory_mib"):
                        group[key].append(value)
    by_count = {n: dict(seconds=round(sum(g["seconds"]), 3),
                        cpu_cores_mean=ratio(sum(g["cpu_cores"]), len(g["cpu_cores"])),
                        gpu_util_pct_mean=ratio(sum(g["gpu_util_pct"]), len(g["gpu_util_pct"])),
                        memory_used_mib_max=max(g["memory_used_mib"], default=None),
                        memory_mib_max=max(g["memory_mib"], default=None)) for n, g in groups.items()}
    return dict(ticks=ticks, metrics={k: stats(v) for k, v in series.items()},
                by_blender_count=by_count, sample_warnings=dict(missing),
                cgroup={**limits, **{k: counters.get(k) for k in COUNTERS}})


def known_sum(values):
    valid = [v for v in values if v is not None]
    return sum(valid) if valid else None


def attempt(folder, sample):
    task = folder / "run/tasks" / ("openvid_" + sample)
    result, trajectory = load(task / "result.json"), load(task / "traj.json")
    timing = load(folder / "timing.json")
    enhance = result.get("enhancement") or {}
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
    requests, calls, enhanced = result.get("n_requests"), result.get("n_calls"), enhance.get("n_requests")
    retries = None
    if None not in (requests, calls, enhanced):
        retries = max(0, requests - calls) + max(0, enhanced - 1)
    return dict(directory=folder.name, elapsed_seconds=timing.get("elapsed_seconds"), api_retries=retries,
                preflight_fallback=int(bool(preflight.get("gpu_fallback"))) if preflight else None,
                rounds=result.get("n_steps"), previews=len(previews) if isinstance(previews, list) else None,
                gpu_fallbacks=sum(bool(r.get("warning")) for r in renders) if renders is not None else None,
                usage_complete=complete, **{k: known_sum(u.get(k) for u in usage) for k in TOKENS})


def sample_record(root, sample, record):
    parent = root / sample
    folders = []
    if parent.is_dir() and parent.resolve() == parent:
        folders = sorted((p for p in parent.iterdir() if re.fullmatch(r"attempt-\d+", p.name)
                          and p.is_dir() and not p.is_symlink()), key=lambda p: int(p.name[8:]))
    attempts = [attempt(p, sample) for p in folders]
    latest = next((a for a in attempts if f"{sample}/{a['directory']}" == record.get("directory")), {})
    count = max(record.get("attempt") or 0, len(attempts))
    fields = (*TOKENS, "elapsed_seconds", "gpu_fallbacks", "preflight_fallback", "api_retries")
    return dict(sample=sample, status=record.get("status", "unknown"), handover=record.get("handover"),
                worker=record.get("worker"), gpu=record.get("gpu"),
                retries=max(0, count - 1), attempts=attempts, latest=latest,
                usage_complete=count == len(attempts) and all(a["usage_complete"] for a in attempts),
                totals={k: known_sum(a[k] for a in attempts) for k in fields})


def summarize(root):
    config, status = load(root / "batch_config.json"), load(root / "batch_status.json")
    states = status.get("samples", {})
    ids = dict.fromkeys([*config.get("samples", []), *states])
    samples = [sample_record(root, s, states.get(s, {})) for s in ids if re.fullmatch(r"\d+", s)]
    counts = Counter(r["status"] for r in samples)
    seconds, hours = number(status.get("elapsed_seconds")), number(status.get("gpu_hours"))
    completed = counts["completed"]
    totals = {k: known_sum(r["totals"][k] for r in samples) for k in TOKENS}
    return dict(run_id=config.get("run_id", root.name), state=status.get("state"),
                num_gpus=config.get("num_gpus"), workers_per_gpu=config.get("workers_per_gpu"),
                elapsed_seconds=seconds, gpu_hours=hours, status_counts=dict(counts),
                completed=completed, failed=counts["failed"] + counts["handover_failed"],
                completed_per_hour=ratio(3600 * completed, seconds), completed_per_gpu_hour=ratio(completed, hours),
                tokens_all_attempts=totals, tokens_per_completed={k: ratio(v, completed) for k, v in totals.items()},
                usage_complete=any(s["attempts"] for s in samples) and all(s["usage_complete"] for s in samples),
                samples=samples, **telemetry(root / "monitoring"))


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
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path)
    args = parser.parse_args()
    directory = args.batch_dir / "monitoring"
    if not directory.is_absolute() or not directory.is_dir() or directory.resolve() != directory:
        parser.error("Expected an existing, absolute batch monitoring directory without symlinks")
    data = summarize(args.batch_dir)
    for suffix, content in ((".json", json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                            (".md", markdown(data))):
        with NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as f:
            f.write(content)
        Path(f.name).replace(directory / ("resource_summary" + suffix))


if __name__ == "__main__":
    main()
