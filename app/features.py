"""Hand-made, CPU-cheap anti-spoof features + an optional MiniFASNet-style ONNX score.

The classifier in liveness.py is trained on YOUR collected data, so these features only need to be
informative, not perfectly calibrated."""
import cv2
import numpy as np

from . import config
from .detect import crop_box

_R = None
_WIN = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
STD_KEYS = {"lap_log", "fft_hf", "sat_mean"}


def _radius(n=128):
    global _R
    if _R is None:
        yy, xx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
        _R = np.sqrt(yy ** 2 + xx ** 2) / n
    return _R


def frame_features(img, face):
    crop = crop_box(img, face.box, 0.1)
    g_full = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g_full, (128, 128), interpolation=cv2.INTER_AREA)
    f = {}

    # sharpness / texture
    f["lap_log"] = float(np.log1p(cv2.Laplacian(g, cv2.CV_64F).var()))
    f["edge_density"] = float(cv2.Canny(g, 50, 150).mean() / 255.0)
    hist = np.bincount((g // 8).ravel(), minlength=32) / g.size
    hist = hist[hist > 0]
    f["entropy"] = float(-(hist * np.log2(hist)).sum())

    # frequency content: screens add moire / pixel-grid energy, prints lose fine detail
    spec = np.fft.fftshift(np.fft.fft2((g.astype(np.float32) - g.mean()) * _WIN))
    P = np.abs(spec) ** 2 + 1e-9
    R = _radius()
    tot = P.sum()
    f["fft_mid"] = float(np.log10(P[(R > 0.10) & (R <= 0.25)].sum() / tot + 1e-9))
    f["fft_hf"] = float(np.log10(P[R > 0.25].sum() / tot + 1e-9))
    mag = np.log1p(np.sqrt(P))
    band = mag[R > 0.15]
    f["fft_peak"] = float((band.max() - np.median(band)) / (band.std() + 1e-6))

    # ENHANCED MOIRE & SCREEN ARTIFACT DETECTORS
    # 1. Directional Harmonic Moire (Screens emit repetitive vertical/horizontal pixel-grid lines)
    horiz_band = mag[58:70, :]
    vert_band = mag[:, 58:70]
    f["moire_horiz_spike"] = float(horiz_band.max() / (horiz_band.mean() + 1e-6))
    f["moire_vert_spike"] = float(vert_band.max() / (vert_band.mean() + 1e-6))

    # 2. Local Binary Pattern (LBP) Texture Uniformity (Real skin has micro-pores; screens/prints have flat or grid grain)
    g_pad = np.pad(g, 1, mode='edge')
    lbp = ((g_pad[1:-1, 1:-1] >= g_pad[:-2, 1:-1]) * 1 +
           (g_pad[1:-1, 1:-1] >= g_pad[2:, 1:-1]) * 2 +
           (g_pad[1:-1, 1:-1] >= g_pad[1:-1, :-2]) * 4 +
           (g_pad[1:-1, 1:-1] >= g_pad[1:-1, 2:]) * 8 +
           (g_pad[1:-1, 1:-1] >= g_pad[:-2, :-2]) * 16 +
           (g_pad[1:-1, 1:-1] >= g_pad[2:, 2:]) * 32)
    lbp_hist = np.bincount(lbp.ravel(), minlength=64) / lbp.size
    lbp_hist = lbp_hist[lbp_hist > 0]
    f["lbp_entropy"] = float(-(lbp_hist * np.log2(lbp_hist)).sum())

    # 3. Specular Screen Reflection & Chromatic Aberration
    # Phone OLED/LCD displays have RGB subpixel shifts visible at close range
    b, g_ch, r = cv2.split(crop)
    f["chroma_diff_rg"] = float(np.abs(r.astype(np.float32) - g_ch.astype(np.float32)).mean() / 255.0)
    f["chroma_diff_bg"] = float(np.abs(b.astype(np.float32) - g_ch.astype(np.float32)).mean() / 255.0)

    # colour / reflectance
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    f["sat_mean"] = float(hsv[..., 1].mean() / 255.0)
    f["sat_std"] = float(hsv[..., 1].std() / 255.0)
    f["val_std"] = float(hsv[..., 2].std() / 255.0)
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    f["cr_mean"] = float(ycc[..., 1].mean() / 255.0)
    f["cb_mean"] = float(ycc[..., 2].mean() / 255.0)
    f["cr_std"] = float(ycc[..., 1].std() / 255.0)
    f["cb_std"] = float(ycc[..., 2].std() / 255.0)
    f["glare"] = float((g_full > 245).mean())

    # context: straight long edges around the face = phone / paper / screen border
    ctx = crop_box(img, face.box, 0.9)
    cg = cv2.cvtColor(ctx, cv2.COLOR_BGR2GRAY)
    ce = cv2.Canny(cg, 60, 160)
    minlen = max(20, int(0.6 * face.box[2]))
    lines = cv2.HoughLinesP(ce, 1, np.pi / 180, threshold=40, minLineLength=minlen, maxLineGap=6)
    n, length = 0, 0.0
    if lines is not None and len(lines) > 0:
        for seg in np.array(lines).reshape(-1, 4):
            x1, y1, x2, y2 = seg
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
            if min(ang, abs(ang - 90), abs(ang - 180)) < 10:
                n += 1
                length += float(np.hypot(x2 - x1, y2 - y1))
    f["ctx_lines"] = float(min(n, 20))
    f["ctx_line_len"] = float(length / (ctx.shape[0] + ctx.shape[1] + 1e-6))
    return f


class AntiSpoof:
    """Local Presentation Attack Detection (PAD) model running via ONNX Runtime (CPUExecutionProvider).
    Supports Dual-Scale MiniFASNetV2-SE inference (2.7x and 4.0x crop extraction and probability fusion),
    standard ImageNet normalization, and local CPU execution."""

    def __init__(self, path=None, path_2_7=None, path_4_0=None):
        import onnxruntime as ort
        import traceback
        from pathlib import Path

        self.sess_unified = None
        self.sess_sota = None
        self.sess_2_7 = None
        self.sess_4_0 = None
        self.sess_fallback = None
        self.ready = False
        self.last_scores = {"score_2_7x": 0.0, "score_4_0x": 0.0, "fused": 0.0}

        p_unified = getattr(config, "UNIFIED_MODEL_PATH", config.MODEL_DIR / "spoofgate_unified.onnx")
        p_sota = getattr(config, "SPOOFGATE_SOTA_PATH", config.MODEL_DIR / "spoofgate_sota.onnx")
        p_2_7 = Path(path_2_7) if path_2_7 else config.MINIFASNET_2_7X_PATH
        p_4_0 = Path(path_4_0) if path_4_0 else config.MINIFASNET_4_0X_PATH
        p_fall = Path(path) if path else config.ANTISPOOF_PATH

        # 0. Try loading Unified SpoofGate Multi-Task Model (Fastest CPU single model)
        if p_unified.exists():
            try:
                self.sess_unified = ort.InferenceSession(str(p_unified), providers=["CPUExecutionProvider"])
                print(f"[PAD] SpoofGate-Unified ONNX session loaded: {p_unified.name}")
            except Exception as e:
                print(f"[WARN] Failed to load SpoofGate-Unified ONNX: {e}")

        # 1. Try loading unified SpoofGate-SOTA distillation model
        if p_sota.exists():
            try:
                self.sess_sota = ort.InferenceSession(str(p_sota), providers=["CPUExecutionProvider"])
                print(f"[PAD] SpoofGate-SOTA Distilled ONNX session loaded: {p_sota.name}")
            except Exception as e:
                print(f"[WARN] Failed to load SpoofGate-SOTA ONNX: {e}")

        # 1. Try loading dedicated 2.7x scale session
        if p_2_7.exists():
            try:
                self.sess_2_7 = ort.InferenceSession(str(p_2_7), providers=["CPUExecutionProvider"])
                print(f"[PAD] MiniFASNet 2.7x ONNX session loaded: {p_2_7.name}")
            except Exception as e:
                print(f"[ERROR] Failed to load MiniFASNet 2.7x ONNX from {p_2_7}: {e}")
                traceback.print_exc()

        # 2. Try loading dedicated 4.0x scale session
        if p_4_0.exists():
            try:
                self.sess_4_0 = ort.InferenceSession(str(p_4_0), providers=["CPUExecutionProvider"])
                print(f"[PAD] MiniFASNet 4.0x ONNX session loaded: {p_4_0.name}")
            except Exception as e:
                print(f"[ERROR] Failed to load MiniFASNet 4.0x ONNX from {p_4_0}: {e}")
                traceback.print_exc()

        # 3. Fallback to general antispoof.onnx
        if self.sess_2_7 is None and self.sess_4_0 is None and p_fall.exists():
            try:
                self.sess_fallback = ort.InferenceSession(str(p_fall), providers=["CPUExecutionProvider"])
                print(f"[PAD] MiniFASNet Fallback ONNX session loaded: {p_fall.name}")
            except Exception as e:
                print(f"[ERROR] Failed to load MiniFASNet Fallback ONNX from {p_fall}: {e}")
                traceback.print_exc()

        active_sess = self.sess_unified or self.sess_sota or self.sess_2_7 or self.sess_fallback
        if active_sess is not None:
            inp = active_sess.get_inputs()[0]
            shp = list(inp.shape)
            self.name = inp.name
            self.nhwc = len(shp) == 4 and shp[-1] in (3, 6)
            hw = shp[1:3] if self.nhwc else shp[2:4]
            self.H = hw[0] if isinstance(hw[0], int) and hw[0] > 0 else 80
            self.W = hw[1] if isinstance(hw[1], int) and hw[1] > 0 else 80
            self.ready = True
        else:
            print("[WARN] No MiniFASNet ONNX sessions could be initialized.")

    def _extract_crop(self, img: np.ndarray, face, scale: float, target_hw=(80, 80)) -> np.ndarray:
        x, y, w, h = face.box
        side = max(w, h) * scale
        cx, cy = x + w / 2.0, y + h / 2.0
        x0, y0 = int(cx - side / 2.0), int(cy - side / 2.0)
        x1, y1 = int(cx + side / 2.0), int(cy + side / 2.0)
        pad = max(0, -x0, -y0, x1 - img.shape[1], y1 - img.shape[0])
        if pad > 0:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
        crop = cv2.resize(img[y0:y1, x0:x1], (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)

        # Channel ordering: Convert BGR to RGB if configured
        if config.ANTISPOOF_COLOR.lower() == "rgb":
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop = crop.astype(np.float32)

        # Normalization
        if config.ANTISPOOF_NORM == "unit":
            crop /= 255.0
        elif config.ANTISPOOF_NORM in ("standard", "imagenet"):
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            crop = (crop / 255.0 - mean) / std
        elif config.ANTISPOOF_NORM == "minifasnet":
            crop = (crop - 127.5) / 128.0

        return crop

    def _run_crop(self, sess, crop_tensor: np.ndarray) -> float:
        inp = sess.get_inputs()[0]
        shp = inp.shape
        is_nhwc = len(shp) == 4 and shp[-1] in (3, 6)
        arr = crop_tensor[None] if is_nhwc else crop_tensor.transpose(2, 0, 1)[None]
        out = sess.run(None, {inp.name: arr})[0]
        flat = out.flatten()
        if len(flat) == 1:
            p_spoof = float(1.0 / (1.0 + np.exp(-flat[0])))
            return float(1.0 - p_spoof if config.ANTISPOOF_REAL_INDEX == 0 else p_spoof)
        else:
            e = np.exp(flat - flat.max())
            p = e / (e.sum() + 1e-9)
            idx = min(config.ANTISPOOF_REAL_INDEX, len(p) - 1)
            return float(p[idx])

    def real_prob(self, img, face) -> float:
        if not self.ready:
            return 0.0
        try:
            # 0. Primary Unified Multi-Task Model (2ms single forward pass on CPU)
            if self.sess_unified is not None:
                face_chip = crop_box(img, face.box, 0.15)
                if face_chip is not None and face_chip.size > 0:
                    fc_rgb = cv2.cvtColor(face_chip, cv2.COLOR_BGR2RGB)
                    res = cv2.resize(fc_rgb, (112, 112), interpolation=cv2.INTER_AREA)
                    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    norm = ((res.astype(np.float32) / 255.0) - mean) / std
                    tensor = norm.transpose(2, 0, 1)[None, ...].astype(np.float32)
                    out = self.sess_unified.run(None, {"input_face": tensor})
                    liveness = out[0].flatten()
                    e = np.exp(liveness - liveness.max())
                    probs = e / (e.sum() + 1e-9)
                    p_live = float(probs[1])  # Index 1 = LIVE
                    self.last_scores = {
                        "score_2_7x": round(float(p_live), 4),
                        "score_4_0x": round(float(p_live), 4),
                        "score_sota": round(float(p_live), 4),
                        "fused": round(float(p_live), 4)
                    }
                    return p_live

            crop_2_7 = self._extract_crop(img, face, scale=config.ANTISPOOF_SCALE)
            crop_4_0 = self._extract_crop(img, face, scale=config.ANTISPOOF_SCALE_SECONDARY)

            # 1. Primary High-Resolution 2.7x Scale (captures micro-textures & pores)
            p_2_7 = 0.5
            if self.sess_2_7 is not None:
                p_2_7 = self._run_crop(self.sess_2_7, crop_2_7)
            elif self.sess_fallback is not None:
                p_2_7 = self._run_crop(self.sess_fallback, crop_2_7)

            # 2. Auxiliary 4.0x Scale Context
            p_4_0 = 0.5
            if self.sess_4_0 is not None:
                p_4_0 = self._run_crop(self.sess_4_0, crop_4_0)
            elif self.sess_fallback is not None:
                p_4_0 = self._run_crop(self.sess_fallback, crop_4_0)

            # 3. Optional SOTA Distillation Network (evaluated on tight & full face chips)
            p_sota = None
            if self.sess_sota is not None:
                try:
                    face_chip = crop_box(img, face.box)
                    if face_chip is not None and face_chip.size > 0:
                        fc_rgb = cv2.cvtColor(face_chip, cv2.COLOR_BGR2RGB)
                        hc, wc = fc_rgb.shape[:2]
                        pad_y, pad_x = max(1, int(hc * 0.12)), max(1, int(wc * 0.12))
                        c1 = cv2.resize(fc_rgb[pad_y:hc - pad_y, pad_x:wc - pad_x], (80, 80))
                        c2 = cv2.resize(fc_rgb, (80, 80))
                        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                        n1 = ((c1.astype(np.float32) / 255.0) - mean) / std
                        n2 = ((c2.astype(np.float32) / 255.0) - mean) / std
                        stacked = np.concatenate([n1, n2], axis=-1).transpose(2, 0, 1)[None, ...].astype(np.float32)
                        out = self.sess_sota.run(None, {self.sess_sota.get_inputs()[0].name: stacked})[0].flatten()
                        e = np.exp(out - out.max())
                        p_sota = float((e / (e.sum() + 1e-9))[1])
                except Exception as ex:
                    print(f"[WARN] SOTA inference pass error: {ex}")

            # Intelligent Multi-Modal Fusion
            if p_sota is not None and self.sess_2_7 is not None:
                fused = float(0.65 * p_2_7 + 0.35 * p_sota)
            elif self.sess_2_7 is not None and self.sess_4_0 is not None:
                if p_2_7 >= 0.70:
                    fused = float(0.88 * p_2_7 + 0.12 * p_4_0)
                else:
                    fused = float(0.60 * p_2_7 + 0.40 * p_4_0)
            else:
                fused = float(p_2_7)

            self.last_scores = {
                "score_2_7x": round(float(p_2_7), 4),
                "score_4_0x": round(float(p_4_0), 4),
                "score_sota": round(float(p_sota), 4) if p_sota is not None else None,
                "fused": round(float(fused), 4)
            }
            return fused
        except Exception as e:
            print(f"[ERROR] MiniFASNet inference exception: {e}")
            import traceback
            traceback.print_exc()
            return 0.0


def check_3d_parallax_residual(faces) -> float:
    """Computes mean reprojection error when fitting a 2D planar homography across face landmarks.
    Flat photos/screens produce very low residual (< 1.2 px).
    Real 3D heads have non-planar nose/eye parallax resulting in higher residual (> 2.0 px)."""
    valid_lms = [f.landmarks for f in faces if f.landmarks is not None]
    if len(valid_lms) < 2:
        return 0.0
    pts0 = valid_lms[0].astype(np.float32)
    pts1 = valid_lms[-1].astype(np.float32)
    try:
        H, _ = cv2.findHomography(pts0, pts1, cv2.RANSAC, 2.0)
        if H is None:
            return 0.0
        proj = cv2.perspectiveTransform(pts0.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = float(np.mean(np.linalg.norm(pts1 - proj, axis=1)))
        return err
    except Exception:
        return 0.0


def burst_features(frames, faces, antispoof=None):
    per, smalls, centers, widths = [], [], [], []
    for img, fc in zip(frames, faces):
        per.append(frame_features(img, fc))
        small = cv2.resize(cv2.cvtColor(crop_box(img, fc.box), cv2.COLOR_BGR2GRAY), (64, 64))
        smalls.append(small.astype(np.float32))
        x, y, w, h = fc.box
        centers.append((x + w / 2, y + h / 2))
        widths.append(w)

    out = {}
    for k in per[0]:
        v = np.array([p[k] for p in per])
        out[k + "_mean"] = float(v.mean())
        if k in STD_KEYS:
            out[k + "_std"] = float(v.std())

    # temporal cues: flat photos move rigidly, replays have different frame-to-frame change
    if len(smalls) > 1:
        diffs = [float(np.abs(smalls[i + 1] - smalls[i]).mean() / 255.0) for i in range(len(smalls) - 1)]
        shifts = [float(np.hypot(centers[i + 1][0] - centers[i][0], centers[i + 1][1] - centers[i][1]) / widths[i])
                  for i in range(len(smalls) - 1)]
        out["t_diff_mean"], out["t_diff_std"] = float(np.mean(diffs)), float(np.std(diffs))
        out["t_shift_mean"], out["t_shift_std"] = float(np.mean(shifts)), float(np.std(shifts))
        out["t_size_std"] = float(np.std(widths) / (np.mean(widths) + 1e-6))
    else:
        for k in ("t_diff_mean", "t_diff_std", "t_shift_mean", "t_shift_std", "t_size_std"):
            out[k] = 0.0

    out["planar_parallax_err"] = check_3d_parallax_residual(faces)

    # Distinguish between synthetic upload bursts (exact frame replicas) and live camera screen/photo freezes
    is_exact_replica = (len(smalls) > 1 and out.get("t_diff_mean", 0.0) == 0.0 and out.get("t_diff_std", 0.0) == 0.0)
    out["is_synthetic_burst"] = float(is_exact_replica)
    out["is_frozen_static"] = float(len(smalls) > 1 and (0.0 < out.get("t_diff_mean", 0.0) < 0.003) and not is_exact_replica)

    if antispoof is not None and getattr(antispoof, "ready", False):
        # Fast Adaptive Keyframe PAD: evaluate MiniFASNet ONNX on top 2 keyframes (sharpest + anchor)
        # Drops redundant neural forward passes from 18 to 6 per request while preserving micro-texture PAD accuracy
        if len(frames) > 2:
            sharpnesses = [float(cv2.Laplacian(cv2.cvtColor(crop_box(im, fc.box), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) for im, fc in zip(frames, faces)]
            best_idx = int(np.argmax(sharpnesses))
            other_idx = 0 if best_idx != 0 else len(frames) - 1
            eval_indices = [best_idx, other_idx]
        else:
            eval_indices = list(range(len(frames)))

        probs = [antispoof.real_prob(frames[i], faces[i]) for i in eval_indices]
        out["antispoof_mean"] = float(np.mean(probs))
        out["antispoof_min"] = float(np.min(probs))
        out["score_2_7x"] = float(antispoof.last_scores.get("score_2_7x", out["antispoof_mean"]))
        out["score_4_0x"] = float(antispoof.last_scores.get("score_4_0x", out["antispoof_mean"]))

    # TASK 6: High-Glare Auto-Compensation (> 210 EV / outdoor sunlight washout)
    face_brightness = [cv2.cvtColor(crop_box(img, fc.box), cv2.COLOR_BGR2GRAY).mean() for img, fc in zip(frames, faces)]
    mean_luminance = float(np.mean(face_brightness))
    out["mean_luminance"] = mean_luminance
    out["glare_compensation_active"] = float(mean_luminance > 210.0)
    return out
