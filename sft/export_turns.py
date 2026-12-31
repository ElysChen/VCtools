"""Export immutable Astra batches as per-decision Qwen training rows, offline."""
import argparse
import base64
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from PIL import Image


# Frozen contracts from job_qwen and the flat Astra tool declaration.
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
            "required": ["command"],
        },
    },
}
ASTRA_TOOL = {"type": "function", **BASH_TOOL["function"]}
MIME = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}


class Rejected(ValueError):
    """Short audit codes only. Never write arbitrary command contents to rejection logs."""


def check(condition, code):
    if not condition:
        raise Rejected(code)


def digest(data):
    return sha256(data).hexdigest()


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def inside(root, relative):
    path = (root / relative).resolve(strict=True)
    check(path.is_relative_to(root), "outside_batch")
    return path


def read(root, name):
    return json.loads(inside(root, name).read_text(encoding="utf8"))


def lines(path):
    with path.open(encoding="utf8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def action(items):
    """Keep only the observable assistant and its one Bash call."""
    visible = [p for p in items if p.get("type") != "reasoning"]
    check(visible and visible[-1]["type"] == "function_call", "missing_call")
    text = []
    for msg in visible[:-1]:
        check(msg["type"] == "message" and msg["role"] == "assistant", "unexpected_output")
        for part in msg["content"]:
            check(part["type"] == "output_text" and isinstance(part["text"], str), "unexpected_text")
            text.append(part["text"])
    call = visible[-1]
    check(call["name"] == "bash" and isinstance(call["call_id"], str) and call["call_id"], "bad_call")
    args = json.loads(call["arguments"])
    check(isinstance(args, dict) and set(args) == {"command"} and isinstance(args["command"], str)
          and args["command"].strip(), "bad_command")
    return {"role": "assistant", "content": "\n".join(text),
            "tool_calls": [{"type": "function", "id": call["call_id"],
                            "function": {"name": "bash", "arguments": args}}]}


def has_images(m):
    return m.get("type") == "function_call_output" and isinstance(m["output"], list) and any(
        p["type"] == "input_image" for p in m["output"])


def correction(m):
    return m.get("extra", {}).get("interrupt_type") == "FormatError"


def expected_input(history, ctx):
    """Check an archived context without reading the final workspace."""
    check([m["role"] for m in history[:2]] == ["system", "user"], "bad_initial_messages")
    groups, latest = [], None
    for i, m in enumerate(history[2:], 2):
        if m.get("object") == "response":
            groups.append([i])
        elif m.get("type") == "function_call_output":
            groups[-1].append(i)
            if has_images(m):
                latest = i
        else:
            check(correction(m), "unexpected_history")
    recent = [i for group in groups[-5:] for i in group]
    fix = len(history) - 1 if correction(history[-1]) else None
    check(ctx["recent_indices"] == recent and ctx["latest_preview_index"] == latest
          and ctx["correction_index"] == fix, "stale_context")
    result = list(history[:2])
    parts = ctx["workspace_parts"]
    if parts is not None:
        check(parts and all(p["type"] == "input_text" for p in parts), "bad_workspace")
        if latest is not None and latest not in recent:
            parts = parts + history[latest]["output"]
        result.append({"role": "user", "content": parts})
    else:
        check(len(history) == 2, "missing_workspace")
    for i in recent:
        m = history[i]
        if m.get("object") == "response":
            result.extend(m["output"])
        elif i != latest and has_images(m):
            report = re.sub(r"\[image \d+ attached below\]", "[earlier image omitted]", m["output"][0]["text"])
            result.append({**m, "output": report})
        else:
            result.append(m)
    if fix is not None:
        result.append(history[fix])
    return result


def to_chat(items, image):
    """Match local Qwen's role and part conversions. Pair tools before template rendering."""
    chat, pending, seen = [], [], set()
    for item in items:
        kind = item.get("type")
        if kind == "reasoning":
            continue
        if kind in ("message", "function_call") and item.get("role", "assistant") == "assistant":
            pending.append(item)
            continue
        if kind == "function_call_output":
            msg = action(pending)
            ref = item["call_id"]
            check(ref == msg["tool_calls"][0]["id"] and ref not in seen, "unmatched_tool")
            seen.add(ref)
            chat.append(msg)
            pending = []
            entry = {"role": "tool", "tool_call_id": ref}
            content = item["output"]
        else:
            check(not pending and item["role"] in ("system", "user") and kind in (None, "message"),
                  "unexpected_message")
            entry = {"role": item["role"]}
            content = item["content"]
        if isinstance(content, list):
            parts = []
            for p in content:
                if p["type"] == "input_image":
                    parts.append({"type": "image", "image": image(p["image_url"])})
                else:
                    check(p["type"] == "input_text" and isinstance(p["text"], str), "bad_part")
                    parts.append({"type": "text", "text": p["text"]})
            content = parts if any("image" in p for p in parts) else "\n".join(p["text"] for p in parts)
        check(isinstance(content, (str, list)), "bad_content")
        chat.append({**entry, "content": content})
    check(not pending, "dangling_call")
    return chat


def load_turn(turn_dir, history, message, frame_hash):
    req = read(turn_dir, "input/request.json")
    mapping = read(turn_dir, "input/images.json")
    reply = read(turn_dir, "output/response.json")
    check(req["tools"] == [ASTRA_TOOL] and not req.get("parallel_tool_calls"), "tool_schema")
    check(reply["status"] == "ok" and message["status"] == "completed"
          and reply["output"] == message["output"], "response_mismatch")
    target = action(reply["output"])
    images, files, embedded = [], {}, {}

    def resolve(marker):
        check(marker == f"<image_{len(images)+1:02d}>", "image_order")
        info = mapping[marker]
        mime = info["mime"]
        check(mime in MIME and info["path"] == f"image/{len(images)+1:02d}.{MIME[mime]}", "image_mapping")
        data = inside(turn_dir, info["path"]).read_bytes()
        path = f"images/{digest(data)}.{MIME[mime]}"
        if not images:
            check(digest(data) == frame_hash, "first_frame_mismatch")
        images.append(path)
        files[path] = (mime, data)
        embedded["data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")] = path
        return path

    messages = to_chat(req["input"], resolve)
    check(0 < len(images) == len(mapping) <= 9, "image_count")
    expected = expected_input(history, message["extra"]["input_context"])
    check(messages == to_chat(expected, embedded.__getitem__), "request_mismatch")
    check(all(m.get("tool_call_id") != target["tool_calls"][0]["id"] for m in messages), "reused_call_id")
    return messages + [target], images, files


def verify_episode(root, row, source):
    sid, tid, attempt = row["sample_id"], row["task_id"], row["attempt"]
    check(all(re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in (sid, tid)), "invalid_id")
    status = read(root, f"{sid}/status.json")
    directory = f"{sid}/attempt-{attempt:03d}"
    check(status["status"] == "completed" and status["handover"] is True
          and row["directory"] == directory and all(status[k] == row[k] for k in
                                                     ("sample_id", "task_id", "attempt", "directory")),
          "incomplete_handover")
    task = f"run/tasks/{tid}"
    for key, rel in {"trajectory": f"{task}/traj.json", "timing": "timing.json", "video": "output.mp4",
                     "input": "input.json"}.items():
        check(row[key] == f"{directory}/{rel}", "invalid_index")
    base = inside(root, directory)
    proof = {}
    for name in ("tasks.json", "timing.json", "output.mp4", f"{task}/result.json", f"{task}/traj.json"):
        with inside(base, name).open("rb") as f:
            proof[Path(name).name] = file_digest(f, "sha256").hexdigest()
    check(proof == status["proof"], "proof_mismatch")
    task_dir = inside(base, task)
    result, traj = read(task_dir, "result.json"), read(task_dir, "traj.json")
    check(result["status"] == "accepted" and result["task_id"] == tid
          and traj["trajectory_format"] == "mini-swe-agent-1.1"
          and traj["info"]["exit_status"] == "Submitted", "not_accepted")
    check(read(base, "input.json") == source and source["task_id"] == tid and source["id"] == sid,
          "input_mismatch")
    check(read(base, "tasks.json") == [{"id": tid, "prompt": source["prompt"],
                                       "first_frame": source["first_frame"]}], "tasks_mismatch")
    hashes = source["input_sha256"]
    check(traj["extensions"]["input_sha256"] == hashes and hashes["id"] == tid
          and digest(source["prompt"].encode()) == hashes["text"] and len(hashes["images"]) == 1,
          "input_hash_mismatch")
    return task_dir, traj["messages"], proof["traj.json"]


def group_key(source):
    # Missing video IDs are common. Keep even re-captioned copies of the same first frame together.
    video = source.get("video_id") or source.get("source", {}).get("video_id")
    return "video:" + digest(str(video).encode()) if video else "frame:" + source["input_sha256"]["images"][0]


def split_groups(groups, ratio, seed, previous):
    split = {}
    for item in previous:
        gid, part = item["group_id"], item["split"]
        check(part in ("train", "val") and split.setdefault(gid, part) == part, "bad_prior_split")
    new = sorted(groups - split.keys())
    random.Random(seed).shuffle(new)
    count = round(len(groups) * ratio)
    if ratio and len(groups) > 1:
        count = min(len(groups) - 1, max(1, count))
    need = count - sum(split.get(gid) == "val" for gid in groups)
    split.update((gid, "val" if i < need else "train") for i, gid in enumerate(new))
    return split


def return_code(messages, i, target):
    nxt = messages[i + 1]
    call = target["tool_calls"][0]
    if nxt.get("role") == "exit":
        check(nxt["extra"]["exit_status"] == "Submitted" and i == len(messages) - 2
              and call["function"]["arguments"]["command"].strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
              "bad_submit")
        return None
    check(nxt["type"] == "function_call_output" and nxt["call_id"] == call["id"], "missing_feedback")
    code = nxt["extra"]["returncode"]
    check(type(code) is int, "bad_returncode")
    return code


def save_images(out, files):
    for rel, (mime, data) in files.items():
        file = out / rel
        if file.exists():
            continue
        with Image.open(BytesIO(data)) as img:
            check(Image.MIME[img.format] == mime, "image_mime")
            img.load()
        file.write_bytes(data)


BAD_RECORD = (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError, Image.DecompressionBombError)


def export(runs, output, val_ratio=0.1, seed=42, splits=None):
    check(0 <= val_ratio < 1, "bad_val_ratio")
    roots = [Path(p).resolve(strict=True) for p in runs]
    check(roots and len({r.name for r in roots}) == len(roots), "duplicate_batch")
    output = Path(output).resolve()
    check(not output.exists() and not any(output.is_relative_to(root) for root in roots), "invalid_output")
    rows = []
    for root in roots:
        inputs = {}
        for s in lines(inside(root, "dataset_manifest.jsonl")):
            check(s["id"] not in inputs, "duplicate_input")
            inputs[s["id"]] = s
        seen = set()
        for row in lines(inside(root, "collection_index.jsonl")):
            sid = row["sample_id"]
            check(sid not in seen and sid in inputs, "ambiguous_index")
            seen.add(sid)
            source = inputs[sid]
            rows.append((root, row, source, group_key(source)))
    groups = {gid for *_, gid in rows}
    group_splits = split_groups(groups, val_ratio, seed, lines(Path(splits)) if splits else [])
    # Refuse a split leak even when source metadata was added/changed in a later batch.
    frames = {}
    for _, _, source, gid in rows:
        frame = source["input_sha256"]["images"][0]
        check(frames.setdefault(frame, group_splits[gid]) == group_splits[gid], "conflicting_frame_split")

    counts, rejects = Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as tmp, ExitStack() as stack:
        data = Path(tmp) / "dataset"
        out = data / "agent"
        (out / "images").mkdir(parents=True)
        files = {k: stack.enter_context((out / f"{k}.jsonl").open("x", encoding="utf8"))
                 for k in ("train", "val")}
        reject_log = stack.enter_context((data / "rejects.jsonl").open("x", encoding="utf8"))
        with (data / "splits.jsonl").open("x", encoding="utf8") as f:
            for gid, part in sorted(group_splits.items()):
                f.write(json_line({"group_id": gid, "split": part}))

        def reject(meta, exc):
            reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
            rejects[reason] += 1
            reject_log.write(json_line({**meta, "reason": reason}))

        seen_traj = set()
        for root, row, source, gid in rows:
            meta = {k: row[k] for k in ("sample_id", "attempt", "task_id")}
            meta.update(run_id=root.name)
            try:
                task, msgs, proof = verify_episode(root, row, source)
                check(proof not in seen_traj, "duplicate_trajectory")
                seen_traj.add(proof)
            except BAD_RECORD as exc:
                reject(meta, exc)
                continue
            counts["verified_episodes"] += 1
            turn = 0
            for i, msg in enumerate(msgs):
                if msg.get("object") != "response" and not correction(msg):
                    continue
                turn += 1
                now = dict(meta, turn=turn, trajectory_sha256=proof)
                counts["candidates"] += 1
                try:
                    check(not correction(msg), "format_error")
                    ctx = msg["extra"]["input_context"]
                    check(ctx["turn_budget"]["next_turn"] == turn, "wrong_turn")
                    chat, images, image_files = load_turn(inside(task, f"run01/{turn:02d}"), msgs[:i], msg,
                                                          source["input_sha256"]["images"][0])
                    code = return_code(msgs, i, chat[-1])
                    now.update(returncode=code)
                    check(code in (0, None), "nonzero_return")
                    save_images(out, image_files)
                    sample = {"id": f"{proof}:{turn}", "source": "agent", "group_id": gid, "tools": [BASH_TOOL],
                              "images": images, "messages": chat, "meta": now}
                except BAD_RECORD as exc:
                    reject(now, exc)
                    continue
                split = group_splits[gid]
                files[split].write(json_line(sample))
                counts[split] += 1
                counts["image_references"] += len(images)
                counts["submissions"] += int(code is None)
        stack.close()
        counts["image_files"] = sum(1 for _ in (out / "images").iterdir())
        report = {"version": 1, "runs": [r.name for r in roots], "seed": seed, "val_ratio": val_ratio,
                  "groups": len(groups), "episodes": len(rows), "counts": dict(counts), "rejects": dict(rejects),
                  "tools_sha256": digest(json_line([BASH_TOOL]).encode())}
        (data / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        data.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=Path, help="splits.jsonl of a previous dataset version")
    args = parser.parse_args()
    report = export(args.run, args.output, args.val_ratio, args.seed, args.splits)
    print(json.dumps(report, indent=2))
    if not report["counts"].get("train"):
        parser.exit(1, "No training rows. Inspect manifest.json and rejects.jsonl.\n")


if __name__ == "__main__":
    main()
