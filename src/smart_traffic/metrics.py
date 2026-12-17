"""Dependency-free COCO-style object detection metrics and YOLO label loader."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from smart_traffic.config import CLASS_NAMES
from smart_traffic.schemas import Detection


def load_yolo_ground_truth(
    label_path: str | Path,
    img_w: int,
    img_h: int,
    class_names: list[str] | None = None,
) -> list[Detection]:
    """Parse normalized YOLO annotation file into pixel-space Detection targets."""
    names = class_names or CLASS_NAMES
    path = Path(label_path)
    if not path.exists():
        return []

    targets: list[Detection] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if cid < 0 or cid >= len(names):
                continue
            cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            x1 = max(0.0, (cx - w / 2.0) * img_w)
            y1 = max(0.0, (cy - h / 2.0) * img_h)
            x2 = min(float(img_w), (cx + w / 2.0) * img_w)
            y2 = min(float(img_h), (cy + h / 2.0) * img_h)
            if x2 <= x1 or y2 <= y1:
                continue
            targets.append(
                Detection(
                    xyxy=(x1, y1, x2, y2),
                    confidence=1.0,
                    class_id=cid,
                    class_name=names[cid],
                )
            )
    return targets


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-point interpolated Average Precision."""
    if recalls.size == 0:
        return 0.0
    mpre = precisions.copy()
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_grid = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, recall_grid, side="left")
    ap_vals = np.zeros_like(recall_grid)
    valid = inds < mpre.size
    ap_vals[valid] = mpre[inds[valid]]
    return float(np.mean(ap_vals))


def _match_predictions(
    preds_by_img: dict[int, list[tuple[float, tuple[float, float, float, float]]]],
    gts_by_img: dict[int, list[tuple[float, float, float, float]]],
    iou_thr: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Match sorted predictions greedily to ground-truth boxes per image."""
    flat_preds: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for img_idx, plist in preds_by_img.items():
        for score, box in plist:
            flat_preds.append((img_idx, score, box))
    flat_preds.sort(key=lambda item: item[1], reverse=True)

    total_gt = sum(len(v) for v in gts_by_img.values())
    if not flat_preds or total_gt == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32), total_gt

    matched_gt: dict[int, np.ndarray] = {
        img_idx: np.zeros(len(boxes), dtype=bool) for img_idx, boxes in gts_by_img.items()
    }
    gt_arrays: dict[int, np.ndarray] = {
        img_idx: np.asarray(boxes, dtype=np.float32) for img_idx, boxes in gts_by_img.items()
    }

    tp = np.zeros(len(flat_preds), dtype=np.float32)
    fp = np.zeros(len(flat_preds), dtype=np.float32)

    for idx, (img_idx, _score, pbox) in enumerate(flat_preds):
        gt_arr = gt_arrays.get(img_idx)
        if gt_arr is None or gt_arr.size == 0:
            fp[idx] = 1.0
            continue
        ious = compute_iou_matrix(np.asarray([pbox], dtype=np.float32), gt_arr)[0]
        best_gt_idx = int(np.argmax(ious))
        best_iou = float(ious[best_gt_idx])
        if best_iou >= iou_thr and not matched_gt[img_idx][best_gt_idx]:
            matched_gt[img_idx][best_gt_idx] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    return tp, fp, total_gt


def evaluate_detections(
    predictions: list[list[Detection]],
    ground_truths: list[list[Detection]],
    class_names: list[str] | None = None,
    conf_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute COCO mAP@50, mAP@50-95, and per-class Precision/Recall/F1/AP50."""
    names = list(class_names or CLASS_NAMES)
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have identical lengths.")

    iou_thresholds = np.round(np.arange(0.50, 0.96, 0.05), 2)
    per_class: dict[str, dict[str, Any]] = {}
    ap50_list: list[float] = []
    ap50_95_list: list[float] = []
    prec_list: list[float] = []
    rec_list: list[float] = []
    f1_list: list[float] = []

    for cid, cname in enumerate(names):
        preds_all: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = defaultdict(list)
        preds_thr: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = defaultdict(list)
        gts_cls: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)

        gt_count = 0
        pred_thr_count = 0
        for img_idx, (img_preds, img_gts) in enumerate(zip(predictions, ground_truths, strict=True)):
            for gt in img_gts:
                if gt.class_id == cid:
                    gts_cls[img_idx].append(gt.xyxy)
                    gt_count += 1
            for pr in img_preds:
                if pr.class_id == cid:
                    preds_all[img_idx].append((pr.confidence, pr.xyxy))
                    if pr.confidence >= conf_threshold:
                        preds_thr[img_idx].append((pr.confidence, pr.xyxy))
                        pred_thr_count += 1

        aps_by_iou: list[float] = []
        for thr in iou_thresholds:
            tp, fp, total_gt = _match_predictions(preds_all, gts_cls, float(thr))
            if total_gt == 0 or tp.size == 0:
                aps_by_iou.append(0.0)
                continue
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / max(total_gt, 1)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            aps_by_iou.append(_compute_ap_101(recalls, precisions))

        ap50 = aps_by_iou[0] if aps_by_iou else 0.0
        ap50_95 = float(np.mean(aps_by_iou)) if aps_by_iou else 0.0

        # Operating-point Precision / Recall / F1 at conf_threshold and IoU=0.50
        tp_op, fp_op, _ = _match_predictions(preds_thr, gts_cls, 0.50)
        tp_sum = int(np.sum(tp_op))
        fp_sum = int(np.sum(fp_op))
        precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
        recall = tp_sum / gt_count if gt_count > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[cname] = {
            "gt_count": gt_count,
            "pred_count": pred_thr_count,
            "ap50": round(ap50, 4),
            "ap50_95": round(ap50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

        if gt_count > 0:
            ap50_list.append(ap50)
            ap50_95_list.append(ap50_95)
            prec_list.append(precision)
            rec_list.append(recall)
            f1_list.append(f1)

    return {
        "num_images": len(ground_truths),
        "conf_threshold": conf_threshold,
        "mAP50": round(float(np.mean(ap50_list)) if ap50_list else 0.0, 4),
        "mAP50_95": round(float(np.mean(ap50_95_list)) if ap50_95_list else 0.0, 4),
        "macro_precision": round(float(np.mean(prec_list)) if prec_list else 0.0, 4),
        "macro_recall": round(float(np.mean(rec_list)) if rec_list else 0.0, 4),
        "macro_f1": round(float(np.mean(f1_list)) if f1_list else 0.0, 4),
        "per_class": per_class,
    }
