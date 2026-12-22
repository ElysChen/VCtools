"""Install the CPython 3.11 Linux bpy wheel, accounting for one known metadata error."""
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

VERSION = "4.5.14"
WHEEL = f"bpy-{VERSION}-cp311-cp311-manylinux_2_28_x86_64.whl"
KNOWN_SHA256 = "1697c44362887e3b714f54035f1167131801249b8b46ff226b615be4ce9cabde"
META = f"bpy-{VERSION}.dist-info/WHEEL"

def run(module, *args):
    subprocess.run([sys.executable, "-I", "-m", module, *args], check=True)

def tag(path):
    with zipfile.ZipFile(path) as z:
        return [line for line in z.read(META).decode().splitlines() if line.startswith("Tag: ")]

def main():
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Use CPython 3.11")
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent / "runtime/tmp") as tmp:
        run("pip", "download", "--dest", tmp, "--only-binary=:all:", "--no-deps", f"bpy=={VERSION}")
        wheel = Path(tmp) / WHEEL
        if not wheel.is_file():
            raise SystemExit("Expected the CPython 3.11 manylinux 2.28 x86_64 bpy wheel")
        correct = ["Tag: cp311-cp311-manylinux_2_28_x86_64"]
        if tag(wheel) != correct:
            with wheel.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if sha != KNOWN_SHA256 or tag(wheel) != ["Tag: cp39-cp39-manylinux_2_28_x86_64"]:
                raise SystemExit("Unknown bpy metadata mismatch. Refusing to change this wheel.")
            # The official cp311 archive contains a cp39 tag. Match the archive's
            # internal label for wheel tags, then restore the actual CPython ABI.
            source = wheel.rename(wheel.with_name(WHEEL.replace("cp311", "cp39")))
            run("wheel", "tags", "--python-tag", "cp311", "--abi-tag", "cp311", str(source))
            if tag(wheel) != correct:
                raise SystemExit("Failed to correct bpy metadata")
            with zipfile.ZipFile(source) as old, zipfile.ZipFile(wheel) as new:
                def contents(z):
                    return {m.filename: (m.CRC, m.file_size) for m in z.infolist()
                            if not m.is_dir() and m.filename not in (META, META.replace("WHEEL", "RECORD"))}
                if contents(old) != contents(new):
                    raise SystemExit("Unexpected changes in bpy archive")
        run("pip", "install", "--no-deps", str(wheel))

if __name__ == "__main__":
    main()
