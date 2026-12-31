"""On-disk Astra dataset plan and per-sample checkpoints. One writer holds the batch lock."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

from astra_dataset import load_dataset
from resource_summary import TOKENS, attempt


def read(path):
    if path.resolve() != path:
        raise ValueError(f"Linked file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    if path.resolve() != path:
        raise ValueError(f"Linked file: {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def line(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode()


def replace_file(path, chunks):
    """Complete writes before replacing the old file, including across UID boundaries."""
    owner = path.parent.stat()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.writelines(chunks)
            f.flush()
            if os.geteuid() == 0:
                os.fchown(f.fileno(), owner.st_uid, owner.st_gid)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def write_json(path, data):
    replace_file(path, [(json.dumps(data, indent=2, allow_nan=False) + "\n").encode()])


class Collection:
    def __init__(self, root, args):
        self.root = root
        self.manifest = root / "dataset_manifest.jsonl"
        self.index = root / "collection_index.jsonl"
        self.entries = load_dataset(args.dataset_root, args.manifest, args.offset, args.limit, args.ids)
        hash_ = hashlib.sha256()
        for entry in self.entries.values():
            hash_.update(line(entry))
        self.config = dict(dataset_sha256=hash_.hexdigest(), count=len(self.entries),
                           mode="manifest" if args.manifest else "directory")

    def check_plan(self):
        if digest(self.manifest) != self.config["dataset_sha256"]:
            raise ValueError("The saved dataset manifest changed")

    def create(self):
        replace_file(self.manifest, (line(e) for e in self.entries.values()))

    def restore(self, rows, previous_completed=0):
        self.check_plan()
        for n in self.entries:
            parent = self.root / n
            if not os.path.lexists(parent):
                continue
            if parent.resolve() != parent or not parent.is_dir():
                raise ValueError(f"Invalid sample directory: {n}")
            path = parent / "status.json"
            if not path.exists():
                if any(parent.glob("attempt-*/run")):
                    raise ValueError(f"Missing status for {n}, inspect previous attempts")
                continue
            row = read(path)
            if (row.get("sample_id") != n or row.get("task_id") != self.entries[n]["task_id"]
                    or row.get("status") not in {"running", "interrupted", "failed", "accepted",
                                                 "completed", "handover_failed"}
                    or not isinstance(row.get("attempt"), int) or row["attempt"] < 1):
                raise ValueError(f"Invalid status for {n}")
            rows[n] = row
        if sum(r["status"] == "completed" for r in rows.values()) < previous_completed:
            raise ValueError("Completed sample records missing. Inspect the batch before resuming.")

    def checkpoint(self, n, row):
        row.update(sample_id=n, task_id=self.entries[n]["task_id"])
        write_json(self.root / n / "status.json", row)

    @staticmethod
    def counts(rows):
        counts = Counter(r["status"] for r in rows.values())
        names = ("pending", "running", "accepted", "completed", "failed", "interrupted", "handover_failed")
        return dict(total=len(rows), **{name: counts[name] for name in names})

    def verify(self, n, folder, row):
        """Bind an accepted attempt to the original input and detect subsequent edits."""
        entry = self.entries[n]
        task = folder / "run/tasks" / entry["task_id"]
        if read(folder / "input.json") != entry:
            raise ValueError(f"{n}: attempt input changed")
        files = [task / "traj.json", task / "result.json", folder / "timing.json",
                 folder / "tasks.json", folder / "output.mp4"]
        proof = {p.name: digest(p) for p in files}
        if (row["status"] in {"accepted", "completed"} or "proof" in row) and row.get("proof") != proof:
            raise ValueError(f"{n}: accepted artifacts changed")
        row["proof"] = proof
        data = attempt(folder, n)
        row["metrics"] = {k: data.get(k) for k in (*TOKENS, "rounds", "elapsed_seconds",
                                                    "usage_complete", "preflight_seconds")}

    def index_line(self, row):
        directory = row["directory"]
        task = row["task_id"]
        return line(dict(sample_id=row["sample_id"], task_id=task, attempt=row["attempt"],
                         directory=directory, input=f"{directory}/input.json",
                         trajectory=f"{directory}/run/tasks/{task}/traj.json",
                         video=f"{directory}/output.mp4", timing=f"{directory}/timing.json",
                         **row["metrics"]))

    def rebuild(self, rows):
        replace_file(self.index, (self.index_line(r) for r in rows.values() if r["status"] == "completed"))

    def append(self, row):
        # A crash between checkpoint and append is reconciled by rebuild() on resume.
        fd = os.open(self.index, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "ab") as f:
            if os.fstat(fd).st_nlink != 1:
                raise ValueError("Expected a private index")
            f.write(self.index_line(row))
