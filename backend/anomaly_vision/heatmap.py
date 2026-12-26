"""Heatmap overlays and region extraction with OpenCV."""
from __future__ import annotations

import cv2
import numpy as np

THRESHOLD = 0.5  # calibrated maps: 0.5 = decision level


def colorize(amap01: np.ndarray) -> np.ndarray:
    """[0,1] map -> BGR JET heatmap."""
    return cv2.applyColorMap((np.clip(amap01, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


def defect_mask(amap01: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Pixels above the threshold AND above half of the peak height (half-max
    over the threshold), so strong defects get tight outlines."""
    peak = float(amap01.max())
    level = max(threshold, threshold + 0.5 * (peak - threshold))
    return (amap01 >= level).astype(np.uint8) if peak >= threshold else np.zeros(amap01.shape, np.uint8)


def visible_map(amap01: np.ndarray, flagged: bool, target: float = 0.65) -> np.ndarray:
    """Make the drawn marks agree with the verdict.

    The verdict (image threshold) and the outlines (pixel threshold) are calibrated separately, so a part can be
    judged defective while no pixel reaches the outline level - the user then sees "defective" with nothing marked
    (21% of flagged held-out photos, worst on photos with many small objects: capsules, candles, macaroni, PCBs).
    For such a part the map above its median is stretched so the hottest area reaches `target`; the background
    stays as it is. The heat keeps its shape (where it points does not change), only the scale for drawing does.
    """
    peak = float(amap01.max())
    if not flagged or peak >= THRESHOLD:
        return amap01
    lo = float(np.median(amap01))
    if peak - lo < 1e-4:
        return amap01
    k = (target - lo) / (peak - lo)
    return np.where(amap01 > lo, lo + (amap01 - lo) * k, amap01).astype(np.float32)


def overlay(image_bgr: np.ndarray, amap01: np.ndarray, threshold: float = 0.5,
            alpha: float = 0.45, label: str | None = None, outline: bool = True) -> np.ndarray:
    """Blend the heatmap over the image and outline regions above threshold (outline=False: heat only)."""
    heat = colorize(amap01)
    # Only tint where the map is meaningfully high, so normal areas stay readable.
    floor = 0.5 * threshold
    weight = np.clip((amap01 - floor) / max(threshold - floor, 1e-6), 0, 1)[..., None] * alpha
    out = (image_bgr.astype(np.float32) * (1 - weight) + heat.astype(np.float32) * weight).astype(np.uint8)
    if outline:
        mask = defect_mask(amap01, threshold)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), max(1, out.shape[1] // 400), cv2.LINE_AA)
    if label:
        cv2.rectangle(out, (0, 0), (out.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(out, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def panel(image_bgr: np.ndarray, amap01: np.ndarray, gt_mask: np.ndarray | None = None,
          threshold: float = 0.5, label: str | None = None) -> np.ndarray:
    """Side-by-side: original | heatmap | overlay (| ground truth)."""
    tiles = [image_bgr, colorize(amap01), overlay(image_bgr, amap01, threshold, label=label)]
    if gt_mask is not None:
        tiles.append(cv2.cvtColor((gt_mask > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    return np.hstack(tiles)


def region_shape_features(amap01: np.ndarray, image_bgr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Hand-crafted descriptors of the most anomalous region (for the classifier).

    [area_frac, elongation, solidity, intensity_delta, color_shift, peak] —
    the same quantities the agent workflow's Region type carries.
    """
    h, w = amap01.shape
    if amap01.max() >= threshold:
        mask = defect_mask(amap01, threshold)
    else:  # below threshold: describe the strongest blob anyway
        mask = (amap01 >= 0.6 * amap01.max()).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros(6, np.float32)
    # Component holding the global peak.
    py, px = np.unravel_index(np.argmax(amap01), amap01.shape)
    comp_id = labels[py, px] or int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    comp = (labels == comp_id).astype(np.uint8)
    area = float(comp.sum())
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(cnt)) or area
    if len(cnt) >= 5:
        _, (a, b), _ = cv2.minAreaRect(cnt)
        elong = max(a, b) / max(1.0, min(a, b))
    else:
        elong = 1.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = comp.astype(bool)
    return np.array([
        area / (h * w),
        np.log(elong),
        min(1.0, area / hull),
        gray[inside].mean() - np.median(gray),
        np.linalg.norm(lab[inside].mean(0)[1:] - np.median(lab.reshape(-1, 3), 0)[1:]) / 50.0,
        float(amap01.max()),
    ], np.float32)
