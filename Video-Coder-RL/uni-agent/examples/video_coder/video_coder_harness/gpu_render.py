"""Select the CUDA device visible to this Blender process and validate its report."""


def check_device(h, report):
    if h.get("render_device") == "GPU" and not report.get("gpu_fallback"):
        validate_gpu(report["gpu"])
        expected = "GPU"
    else:
        expected = "CPU"
    if report["settings"]["device"] != expected:
        raise ValueError("Unexpected Cycles device")


def validate_gpu(gpu):
    if gpu["backend"] != "CUDA" or "A800" not in gpu["name"] or gpu["cpu_enabled"]:
        raise RuntimeError("Expected CUDA A800 only")


def cuda(bpy):
    import _cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    devices = [d for d in prefs.devices if d.type == "CUDA"]
    if len(devices) != 1 or "A800" not in devices[0].name:
        raise RuntimeError(f"Expected exactly one assigned CUDA A800, got {[d.name for d in devices]}")
    for d in prefs.devices:
        d.use = d.type == "CUDA" and d.id == devices[0].id
    if not prefs.has_active_device() or not _cycles.set_device_override("CUDA"):
        raise RuntimeError("CUDA override unavailable")
    gpu = dict(name=devices[0].name, backend="CUDA", id=devices[0].id,
               cpu_enabled=any(d.use and d.type == "CPU" for d in prefs.devices))
    validate_gpu(gpu)
    return gpu
