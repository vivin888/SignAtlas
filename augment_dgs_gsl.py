"""
Video-level Data Augmentation Pipeline for DGS and GSL in FYP-DataSet-main.

Generates label-preserving augmented videos into separate folders:
  FYP-DataSet-main/DGS/augmented_videos/<aug_type>/<video_file>
  FYP-DataSet-main/GSL/augmented_videos/<aug_type>/<video_file>

Every augmented video keeps the exact same filename as its original so
search_similar_videos.py and dataset_explorer.py link it directly to the
parent concept group, .sigml file, and HamNoSys attributes.

Usage:
  python augment_dgs_gsl.py --words one
  python augment_dgs_gsl.py --lang DGS GSL --limit 50 --workers 4
  python augment_dgs_gsl.py --all --workers 6
"""

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import imageio_ffmpeg
import numpy as np

from search_similar_videos import DATASET_DIR, filter_videos, load_index

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

DGS_AUG_TYPES = [
    "crop_main_panel_upscale",
    "background_replacement",
    "brightness_contrast",
    "color_hue_saturation",
    "gaussian_blur",
    "compression_artefacts",
    "sensor_noise",
    "scale_shift",
    "small_rotation",
    "speed_change",
    "start_end_trim",
    "frame_dropout",
    "occlusion_patch",
]

GSL_AUG_TYPES = [
    "upscale_640x480",
    "background_replacement",
    "brightness_contrast",
    "color_hue_saturation",
    "gaussian_blur",
    "compression_artefacts",
    "sensor_noise",
    "scale_shift",
    "small_rotation",
    "speed_change",
    "start_end_trim",
    "frame_dropout",
    "occlusion_patch",
]


def read_video_frames(video_path):
    """Reads all BGR frames and FPS from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 25.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, float(fps)


def write_video_h264(frames, out_path, fps=25.0, crf=23):
    """Encodes BGR frames to browser-playable H.264 MP4 via ffmpeg."""
    if not frames:
        return False
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    h, w = frames[0].shape[:2]
    # H.264 yuv420p requires even width and height
    w_even = w - (w % 2)
    h_even = h - (h % 2)
    tmp_path = out_path + ".tmp.mp4"
    cmd = [
        FFMPEG_EXE, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{w_even}x{h_even}",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        tmp_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames:
            if fr.shape[1] != w_even or fr.shape[0] != h_even:
                fr = fr[:h_even, :w_even]
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        ret = proc.wait(timeout=60)
        if ret == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, out_path)
            return True
    except Exception:
        pass
    finally:
        if proc.poll() is None:
            proc.kill()
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return False


def _estimate_person_mask(frame):
    """Estimates a soft foreground mask for static-camera studio signing clips."""
    h, w = frame.shape[:2]
    small_w, small_h = 160, max(90, int(160 * h / max(1, w)))
    small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((small_h, small_w), np.uint8)
    # Border pixels are likely background; central upper-middle is likely signer
    mask[:, :] = cv2.GC_PR_BGD
    mask[:6, :] = cv2.GC_BGD
    mask[:, :8] = cv2.GC_BGD
    mask[:, -8:] = cv2.GC_BGD
    cx1, cx2 = int(small_w * 0.25), int(small_w * 0.75)
    cy1, cy2 = int(small_h * 0.12), int(small_h * 0.92)
    mask[cy1:cy2, cx1:cx2] = cv2.GC_PR_FGD
    core_x1, core_x2 = int(small_w * 0.38), int(small_w * 0.62)
    core_y1, core_y2 = int(small_h * 0.20), int(small_h * 0.80)
    mask[core_y1:core_y2, core_x1:core_x2] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except Exception:
        fg = np.zeros((small_h, small_w), np.float32)
        fg[cy1:cy2, cx1:cx2] = 1.0

    fg = cv2.GaussianBlur(fg, (9, 9), 0)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]


def _make_synthetic_background(h, w, rng):
    """Generates a realistic non-uniform studio/room background."""
    c1 = rng.integers(45, 210, size=3, dtype=np.int32)
    c2 = rng.integers(45, 210, size=3, dtype=np.int32)
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    alpha = 0.65 * gy + 0.35 * gx
    bg = (c1 * (1.0 - alpha) + c2 * alpha).astype(np.float32)
    noise = rng.normal(0, 6.0, size=(h // 4 + 1, w // 4 + 1, 3)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def apply_augmentation(frames, fps, aug_type, lang, seed):
    """Applies a single label-preserving video augmentation and returns (new_frames, out_fps)."""
    if not frames:
        return [], fps
    rng = np.random.default_rng(seed)
    h, w = frames[0].shape[:2]

    if aug_type == "crop_main_panel_upscale":
        out = []
        for fr in frames:
            # Crop central/left main panel if multi-panel wide aspect ratio
            if w / max(1, h) > 1.65:
                cw = int(w * 0.62)
                x0 = int((w - cw) * 0.25)
                fr = fr[:, x0:x0 + cw]
            out.append(cv2.resize(fr, (640, 480), interpolation=cv2.INTER_CUBIC))
        return out, 25.0

    if aug_type == "upscale_640x480":
        return [cv2.resize(fr, (640, 480), interpolation=cv2.INTER_CUBIC) for fr in frames], 25.0

    if aug_type == "background_replacement":
        fg_mask = _estimate_person_mask(frames[len(frames) // 2])
        bg = _make_synthetic_background(h, w, rng).astype(np.float32)
        out = []
        for fr in frames:
            comp = fr.astype(np.float32) * fg_mask + bg * (1.0 - fg_mask)
            out.append(np.clip(comp, 0, 255).astype(np.uint8))
        return out, fps

    if aug_type == "brightness_contrast":
        alpha = float(rng.choice([rng.uniform(0.75, 0.88), rng.uniform(1.12, 1.28)]))
        beta = float(rng.uniform(-24, 24))
        return [cv2.convertScaleAbs(fr, alpha=alpha, beta=beta) for fr in frames], fps

    if aug_type == "color_hue_saturation":
        hue_shift = int(rng.choice([rng.integers(-25, -10), rng.integers(10, 25)]))
        sat_scale = float(rng.uniform(0.80, 1.20))
        out = []
        for fr in frames:
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
            hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * sat_scale, 0, 255).astype(np.int16)
            out.append(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR))
        return out, fps

    if aug_type == "gaussian_blur":
        k = int(rng.choice([3, 5, 7]))
        return [cv2.GaussianBlur(fr, (k, k), 0) for fr in frames], fps

    if aug_type == "compression_artefacts":
        q = int(rng.integers(32, 65))
        out = []
        for fr in frames:
            ok, enc = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            out.append(cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else fr)
        return out, fps

    if aug_type == "sensor_noise":
        sigma = float(rng.uniform(8.0, 14.0))
        out = []
        for fr in frames:
            noise = rng.normal(0.0, sigma, size=fr.shape).astype(np.float32)
            out.append(np.clip(fr.astype(np.float32) + noise, 0, 255).astype(np.uint8))
        return out, fps

    if aug_type == "scale_shift":
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-0.04, 0.04) * w)
        ty = float(rng.uniform(-0.04, 0.04) * h)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        return [
            cv2.warpAffine(fr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for fr in frames
        ], fps

    if aug_type == "small_rotation":
        angle = float(rng.choice([rng.uniform(-9.0, -4.5), rng.uniform(4.5, 9.0)]))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return [
            cv2.warpAffine(fr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for fr in frames
        ], fps

    if aug_type == "speed_change":
        factor = float(rng.choice([0.82, 1.18]))
        n = len(frames)
        new_n = max(8, int(round(n / factor)))
        idxs = np.clip(np.round(np.linspace(0, n - 1, new_n)).astype(int), 0, n - 1)
        return [frames[i] for i in idxs], fps

    if aug_type == "start_end_trim":
        n = len(frames)
        if n > 14:
            trim_s = int(rng.integers(1, min(4, n // 6) + 1))
            trim_e = int(rng.integers(1, min(4, n // 6) + 1))
            return frames[trim_s:n - trim_e], fps
        return frames, fps

    if aug_type == "frame_dropout":
        n = len(frames)
        drop_prob = float(rng.uniform(0.06, 0.10))
        out = [frames[0]]
        for i in range(1, n - 1):
            if rng.random() >= drop_prob:
                out.append(frames[i])
        if n > 1:
            out.append(frames[-1])
        return out, fps

    if aug_type == "occlusion_patch":
        pw = max(14, int(w * rng.uniform(0.08, 0.12)))
        ph = max(14, int(h * rng.uniform(0.08, 0.12)))
        corner = int(rng.integers(0, 4))
        x0 = 6 if corner in (0, 2) else max(0, w - pw - 6)
        y0 = 6 if corner in (0, 1) else max(0, h - ph - 6)
        color = tuple(int(c) for c in rng.integers(20, 90, size=3))
        out = []
        for fr in frames:
            cp = fr.copy()
            cv2.rectangle(cp, (x0, y0), (x0 + pw, y0 + ph), color, -1)
            out.append(cp)
        return out, fps

    return frames, fps


def process_one_video(task):
    """Worker function: generates all requested augmentations for one original video."""
    lang, src_rel, vf, sigml_rel, aug_types, overwrite = task
    src_full = os.path.join(DATASET_DIR, src_rel.replace("/", os.sep))
    if not os.path.exists(src_full) or os.path.getsize(src_full) == 0:
        return []

    needed = []
    for atype in aug_types:
        out_rel = f"{lang}/augmented_videos/{atype}/{vf}"
        out_full = os.path.join(DATASET_DIR, out_rel.replace("/", os.sep))
        if overwrite or not (os.path.exists(out_full) and os.path.getsize(out_full) > 0):
            needed.append((atype, out_rel, out_full))

    if not needed:
        return [(lang, atype, f"{lang}/augmented_videos/{atype}/{vf}", src_rel, sigml_rel or "", "skipped_existing") for atype in aug_types]

    frames, fps = read_video_frames(src_full)
    if not frames:
        return []

    results = []
    base_seed = abs(hash((lang, vf))) % (2**31 - 1)
    for idx, (atype, out_rel, out_full) in enumerate(needed):
        seed = (base_seed + idx * 1009 + abs(hash(atype))) % (2**31 - 1)
        aug_frames, out_fps = apply_augmentation(frames, fps, atype, lang, seed)
        crf = 34 if atype == "compression_artefacts" else 23
        ok = write_video_h264(aug_frames, out_full, fps=out_fps, crf=crf)
        status = "created" if ok else "failed"
        results.append((lang, atype, out_rel, src_rel, sigml_rel or "", status))
    return results


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Generate DGS & GSL video augmentations into augmented_videos/<type>/ folders.")
    parser.add_argument("--lang", nargs="+", choices=["DGS", "GSL"], default=["DGS", "GSL"], help="Languages to augment")
    parser.add_argument("--words", nargs="+", default=None, help="Specific concept words to augment (e.g. --words one accept)")
    parser.add_argument("--limit", type=int, default=None, help="Max original videos per language to process")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing augmented videos")
    parser.add_argument("--all", action="store_true", help="Process all DGS & GSL original videos")
    args = parser.parse_args()

    idx = load_index(force_rebuild=False)
    tasks_by_key = {}

    if args.words:
        for w in args.words:
            res = filter_videos(query=w, index_data=idx, languages=args.lang, include_augmented=False)
            for it in res["videos"]:
                lg = it["language"]
                key = (lg, it["video_file"])
                if key not in tasks_by_key:
                    aug_types = DGS_AUG_TYPES if lg == "DGS" else GSL_AUG_TYPES
                    tasks_by_key[key] = (lg, it["relative_path"], it["video_file"], it.get("sigml_rel_path"), aug_types, args.overwrite)
    else:
        res = filter_videos(query=None, index_data=idx, languages=args.lang, include_augmented=False)
        counts = {"DGS": 0, "GSL": 0}
        for it in res["videos"]:
            lg = it["language"]
            if args.limit is not None and counts[lg] >= args.limit:
                continue
            key = (lg, it["video_file"])
            if key not in tasks_by_key:
                counts[lg] += 1
                aug_types = DGS_AUG_TYPES if lg == "DGS" else GSL_AUG_TYPES
                tasks_by_key[key] = (lg, it["relative_path"], it["video_file"], it.get("sigml_rel_path"), aug_types, args.overwrite)

    tasks = list(tasks_by_key.values())
    print(f"Queued {len(tasks)} original videos across {args.lang} ({sum(len(t[4]) for t in tasks)} target augmented clips)...")

    manifest_rows = {"DGS": [], "GSL": []}
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(process_one_video, t) for t in tasks]
        for fut in as_completed(futs):
            done += 1
            for row in fut.result():
                manifest_rows[row[0]].append(row)
            if done % 25 == 0 or done == len(tasks):
                print(f"Progress: {done}/{len(tasks)} source videos processed")

    for lg in args.lang:
        aug_root = os.path.join(DATASET_DIR, lg, "augmented_videos")
        if manifest_rows[lg]:
            os.makedirs(aug_root, exist_ok=True)
            mpath = os.path.join(aug_root, "augmentation_manifest.csv")
            with open(mpath, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["language", "augmentation_type", "augmented_rel_path", "source_rel_path", "sigml_rel_path", "status"])
                w.writerows(sorted(manifest_rows[lg]))
            created = sum(1 for r in manifest_rows[lg] if r[5] == "created")
            skipped = sum(1 for r in manifest_rows[lg] if r[5] == "skipped_existing")
            print(f"{lg}: {created} created, {skipped} existing -> {mpath}")


if __name__ == "__main__":
    main()
