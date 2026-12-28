"""CPU-only, image-only analysis. Runs in CGUA/components/vision without provider credentials."""
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[5]
ASSETS = ROOT / "envs/runtime/vision"
WEIGHTS = {
    "sam2.pt": "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    "moge.pt": "79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc",
}


def checkpoint(name):
    path = ASSETS / "weights" / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS[name]:
            raise ValueError("Unexpected checkpoint: " + name)
    return str(path)


def segment(rgb):
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", checkpoint("sam2.pt"),
                       device="cpu", apply_postprocessing=False)
    generator = SAM2AutomaticMaskGenerator(model, points_per_side=16, points_per_batch=16,
                                          pred_iou_thresh=0.70, stability_score_thresh=0.88,
                                          min_mask_region_area=0)
    masks = generator.generate(rgb)
    # Keep distinctive small regions as well as large subjects. Avoid near duplicates.
    def score(m):
        area = m["area"] / rgb.shape[0] / rgb.shape[1]
        return m["predicted_iou"] * m["stability_score"] * min(area / .02, 1) ** .20

    keep = []
    for m in sorted(masks, key=score, reverse=True):
        mask = m["segmentation"]
        if not .0009 <= mask.mean() <= .88:
            continue
        if any((mask & b).sum() > .84 * (mask | b).sum() for b in keep):
            continue
        keep.append(mask)
        if len(keep) == 12:
            break
    return sorted(keep, key=lambda a: cv2.boundingRect(a.astype(np.uint8))[:2])


def estimate(rgb):
    sys.path.insert(0, str(ASSETS / "src/MoGe"))
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(checkpoint("moge.pt")).cpu().eval()
    x = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255
    result = model.infer(x, resolution_level=2, use_fp16=False, force_projection=True)
    points = result["points"].numpy()
    k = result["intrinsics"].numpy()
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid intrinsics")
    return points, k


def numbers(x):
    return [round(float(v), 5) for v in x]


def camera_layout(k, w, h):
    # MoGe returns normalized OpenCV intrinsics, with principal point at (0.5, 0.5).
    fx, fy, cx, cy = map(float, (k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
    camera = dict(focal_px=numbers([fx*w, fy*h]), principal_uv=numbers([cx, cy]),
                  fov_x_deg=round(math.degrees(2 * math.atan(.5 / fx)), 3))
    blender = dict(location=[0, 0, 0], rotation_euler=[0, 0, 0],
                   sensor_fit="HORIZONTAL", sensor_width_mm=36, lens_mm=round(36*fx, 4),
                   shift_xy=numbers([.5-cx, (cy-.5)*h/w]))
    return camera, blender


def cv_to_blender(points):
    return points * np.array([1., -1., -1.])


def mask_geometry(rgb, mask, points):
    h, w = mask.shape
    binary = mask.astype(np.uint8)
    y, x = np.nonzero(mask)
    x0, y0, bw, bh = cv2.boundingRect(binary)
    feature = dict(
        center_uv=numbers([(x.mean()+.5)/w, (y.mean()+.5)/h]),
        bbox_uv=numbers([x0/w, y0/h, (x0+bw)/w, (y0+bh)/h]),
        area_ratio=round(float(mask.mean()), 5),
        median_srgb="#" + "".join("%02x" % int(c) for c in np.median(rgb[mask], axis=0)),
        cropped=[edge for edge, flag in zip(("left", "top", "right", "bottom"),
                 (x0 == 0, y0 == 0, x0+bw == w, y0+bh == h)) if flag],
    )
    contour = max(cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                  key=cv2.contourArea)
    if len(contour) >= 5:
        center, axes, angle = cv2.fitEllipse(contour)
        if min(axes) > 3 and max(axes) <= 1.2*max(w, h):
            local = (contour.reshape(-1, 2) - center) @ cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2].T
            residual = abs(np.linalg.norm(local*2/axes, axis=1)-1).mean()
            if residual < .105:
                feature["ellipse_uv_axes_px_angle_deg"] = numbers(
                    [(center[0]+.5)/w, (center[1]+.5)/h, *axes, angle])
    (_, _), (a, b), theta = cv2.minAreaRect(contour)
    if min(a, b) > 0 and max(a, b) > 1.3*min(a, b):
        feature["long_axis_clockwise_deg"] = round((theta + (90 if b > a else 0)) % 180, 1)

    geometry = None
    if points is not None:
        core = cv2.erode(binary, np.ones((3, 3), np.uint8)).astype(bool)
        xyz = points[core]
        valid = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
        if len(valid) >= max(24, .45*len(xyz)):
            lo, hi = np.percentile(cv_to_blender(valid), [5, 95], axis=0)
            feature["depth_p10_p50_p90"] = numbers(np.percentile(valid[:, 2], [10, 50, 90]))
            geometry = dict(location=numbers((lo+hi)/2), visible_extent=numbers(hi-lo))
    return feature, geometry


def relations(masks, objects):
    pairs = []
    for i, a in enumerate(masks):
        x = list(objects)[i]
        edge = cv2.dilate(a.astype(np.uint8), np.ones((7, 7), np.uint8))
        for j in range(i+1, len(masks)):
            y, b = list(objects)[j], masks[j]
            o, p = objects[x], objects[y]
            dx, dy = np.subtract(o["center_uv"], p["center_uv"])
            intersection = (a & b).sum()
            nearby = bool((edge & b).any())
            tags = []
            if abs(dx) > .04:
                tags.append("left_of" if dx < 0 else "right_of")
            if abs(dy) > .04:
                tags.append("above" if dy < 0 else "below")
            if intersection:
                tags.append("overlap_2d")
                if intersection > .9 * min(a.sum(), b.sum()):
                    tags.append("within_2d" if a.sum() < b.sum() else "contains_2d")
            elif nearby:
                tags.append("near_boundary_2d")
            z1, z2 = [v.get("depth_p10_p50_p90") for v in (o, p)]
            if z1 and z2 and (z1[2] < z2[0] or z2[2] < z1[0]):
                tags.append("nearer_est" if z1[1] < z2[1] else "farther_est")
            if tags:
                pairs.append(((not nearby, dx*dx+dy*dy), [x, tags, y]))
    return [v for _, v in sorted(pairs)[:16]]


def annotate(rgb, masks):
    image = rgb.copy()
    used = np.zeros(rgb.shape[:2], np.uint8)
    h, w = used.shape
    for idx, mask in enumerate(masks, 1):
        color = tuple(int(x) for x in cv2.cvtColor(np.uint8([[[(idx*47)%180, 220, 255]]]),
                                                   cv2.COLOR_HSV2RGB)[0, 0])
        binary = mask.astype(np.uint8)
        contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(image, contours, -1, color, 1)
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        dist[used > 0] = 0
        x, y = cv2.minMaxLoc(dist if dist.max() else binary)[3]
        x, y = min(max(x, 14), w-15), min(max(y, 12), h-13)
        cv2.rectangle(used, (x-28, y-22), (x+28, y+22), 1, -1)
        cv2.rectangle(image, (x-13, y-10), (x+13, y+10), color, -1)
        cv2.putText(image, f"{idx:02}", (x-10, y+6), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (0, 0, 0), 2, cv2.LINE_AA)
    return image


@torch.inference_mode()
def main(path, dest):
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(0)
    rgb = np.array(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]
    masks = segment(rgb)
    gc.collect()
    camera, blender, points = {}, {}, None
    try:
        points, k = estimate(rgb)
        camera, blender = camera_layout(k, w, h)
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        print("Depth unavailable:", type(exc).__name__, file=sys.stderr)
    objects, locations = {}, {}
    for idx, mask in enumerate(masks, 1):
        name = f"obj_{idx:02}"
        objects[name], location = mask_geometry(rgb, mask, points)
        if location:
            locations[name] = location
    result = dict(IMAGE=dict(width=w, height=h, uv_origin="top_left"),
                  CAMERA=camera, OBJECTS=objects, RELATIONS=relations(masks, objects),
                  BLENDER_LAYOUT=dict(camera=blender, objects=locations, units="estimated common scale",
                                      axes="camera at origin looking down -Z, +Y up"))
    Image.fromarray(annotate(rgb, masks)).save(dest / "first_frame_annotated.png")
    (dest / "measurements.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

