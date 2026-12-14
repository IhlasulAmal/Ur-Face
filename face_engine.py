import math
import os
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _nms(dets: np.ndarray, thresh: float = 0.4) -> list[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """Direct ONNXRuntime SCRFD-500M face detector (supports far, tilted, & partially occluded faces)."""

    def __init__(self, model_path: str, input_size: tuple[int, int] = (640, 640)):
        self.input_size = input_size
        self.fmc = 3
        self.feat_stride_fpn = [8, 16, 32]
        self.num_anchors = 2
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key in self._center_cache:
            return self._center_cache[key]
        anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        anchor_centers = (anchor_centers * stride).reshape((-1, 2))
        if self.num_anchors > 1:
            anchor_centers = np.stack([anchor_centers] * self.num_anchors, axis=1).reshape((-1, 2))
        self._center_cache[key] = anchor_centers
        return anchor_centers

    @staticmethod
    def _passes_geometric_face_filter(bbox: list[float], kps: np.ndarray) -> bool:
        """Strict anatomical sanity check for borderline detections (e.g. masked faces)."""
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < 48.0 or bh < 48.0:
            return False

        aspect = bw / max(1.0, bh)
        if not (0.60 <= aspect <= 1.35):
            return False

        le, re, nose, lm, rm = kps
        # Left eye must be to the left of right eye
        if re[0] <= le[0]:
            return False

        eye_dist = float(np.linalg.norm(re - le))
        if not (0.20 * bw <= eye_dist <= 0.70 * bw):
            return False

        eye_mid_y = (le[1] + re[1]) / 2.0
        mouth_mid_y = (lm[1] + rm[1]) / 2.0
        # Vertical anatomical order: eyes -> nose -> mouth
        if not (eye_mid_y < nose[1] < mouth_mid_y):
            return False

        # Eyes should lie in the upper 65% of the face box
        if not (y1 - 0.05 * bh <= eye_mid_y <= y1 + 0.65 * bh):
            return False

        # All 5 keypoints must stay within the bbox (+10% tolerance)
        pad_x, pad_y = 0.10 * bw, 0.10 * bh
        for px, py in kps:
            if not (x1 - pad_x <= px <= x2 + pad_x and y1 - pad_y <= py <= y2 + pad_y):
                return False

        return True

    def detect(
        self,
        img_bgr: np.ndarray,
        det_thresh: float = 0.38,
        soft_thresh: float = 0.28,
        nms_thresh: float = 0.40,
        max_faces: int = 8,
    ) -> list[dict[str, Any]]:
        orig_h, orig_w = img_bgr.shape[:2]
        in_w, in_h = self.input_size

        im_ratio = orig_h / float(orig_w)
        model_ratio = in_h / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = in_w
            new_h = max(1, int(new_w * im_ratio))

        det_scale = new_h / float(orig_h)
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Gentle CLAHE boost if frame is noticeably dim (helps far/low-light faces)
        if float(resized.mean()) < 85.0:
            lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            resized = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        candidate_thresh = min(det_thresh, soft_thresh)
        scores_list = []
        bboxes_list = []
        kpss_list = []

        for idx, stride in enumerate(self.feat_stride_fpn):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + self.fmc].reshape(-1, 4) * stride
            kps_preds = net_outs[idx + self.fmc * 2].reshape(-1, 10) * stride

            height = in_h // stride
            width = in_w // stride
            centers = self._get_anchor_centers(height, width, stride)

            pos_inds = np.where(scores >= candidate_thresh)[0]
            if pos_inds.size == 0:
                continue

            pos_scores = scores[pos_inds]
            pos_centers = centers[pos_inds]
            pos_bbox = bbox_preds[pos_inds]
            pos_kps = kps_preds[pos_inds]

            x1 = pos_centers[:, 0] - pos_bbox[:, 0]
            y1 = pos_centers[:, 1] - pos_bbox[:, 1]
            x2 = pos_centers[:, 0] + pos_bbox[:, 2]
            y2 = pos_centers[:, 1] + pos_bbox[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], axis=-1)

            kps = np.empty((pos_inds.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = pos_centers[:, 0] + pos_kps[:, 2 * k]
                kps[:, k, 1] = pos_centers[:, 1] + pos_kps[:, 2 * k + 1]

            scores_list.append(pos_scores[:, None])
            bboxes_list.append(bboxes)
            kpss_list.append(kps)

        if not scores_list:
            return []

        scores_all = np.vstack(scores_list)
        bboxes_all = np.vstack(bboxes_list) / det_scale
        kpss_all = np.vstack(kpss_list) / det_scale

        dets = np.hstack((bboxes_all, scores_all)).astype(np.float32)
        keep = _nms(dets, nms_thresh)

        results: list[dict[str, Any]] = []
        for idx in keep:
            x1, y1, x2, y2, score = dets[idx]
            x1 = max(0.0, min(float(orig_w - 1), float(x1)))
            y1 = max(0.0, min(float(orig_h - 1), float(y1)))
            x2 = max(x1 + 1.0, min(float(orig_w), float(x2)))
            y2 = max(y1 + 1.0, min(float(orig_h), float(y2)))
            bbox = [x1, y1, x2, y2]
            kps_item = kpss_all[idx].copy()

            # Stage 2: borderline detections (e.g. masked faces) must pass strict geometric filter
            if float(score) < det_thresh and not self._passes_geometric_face_filter(bbox, kps_item):
                continue

            results.append(
                {
                    "bbox": bbox,
                    "det_score": float(score),
                    "kps": kps_item,
                }
            )
            if len(results) >= max_faces:
                break
        return results


class ArcFaceRecognizer:
    """Direct ONNXRuntime ArcFace W600K MobileFaceNet (512-dim L2-normalized embedding)."""

    def __init__(self, model_path: str):
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def align_face(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(
            kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS
        )
        if M is None:
            # Fallback crop if affine fails on extreme angle
            x1, y1 = np.min(kps, axis=0)
            x2, y2 = np.max(kps, axis=0)
            pad = max(x2 - x1, y2 - y1) * 0.6
            h, w = img_bgr.shape[:2]
            cx1 = max(0, int(x1 - pad))
            cy1 = max(0, int(y1 - pad))
            cx2 = min(w, int(x2 + pad))
            cy2 = min(h, int(y2 + pad))
            crop = img_bgr[cy1:cy2, cx1:cx2]
            return cv2.resize(crop, (112, 112)) if crop.size else np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)

    @staticmethod
    def _normalize_face_lighting(aligned_bgr: np.ndarray) -> np.ndarray:
        """Gentle LAB CLAHE on the 112x112 face crop to balance left/right shadow asymmetry."""
        lab = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        # Apply only when face is dim or has strong left-right brightness contrast
        left_mean = float(l_ch[:, :56].mean())
        right_mean = float(l_ch[:, 56:].mean())
        if float(l_ch.mean()) < 115.0 or abs(left_mean - right_mean) > 18.0:
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
            l_ch = clahe.apply(l_ch)
            return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return aligned_bgr

    def _embed_aligned(self, aligned_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        feat = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        norm = float(np.linalg.norm(feat)) or 1.0
        return (feat / norm).astype(np.float32)

    def get_embedding(self, img_bgr: np.ndarray, kps: np.ndarray, use_flip_tta: bool = True) -> np.ndarray:
        aligned = self._normalize_face_lighting(self.align_face(img_bgr, kps))
        emb = self._embed_aligned(aligned)
        if use_flip_tta:
            flipped = cv2.flip(aligned, 1)
            emb_flip = self._embed_aligned(flipped)
            combined = emb + emb_flip
            norm = float(np.linalg.norm(combined)) or 1.0
            return (combined / norm).astype(np.float32)
        return emb


class MiniFASNetAntiSpoof:
    """Silent-Face-Anti-Spoofing MiniFASNetV2 ONNX (scale=2.7, 80x80 BGR)."""

    def __init__(self, model_path: str, scale: float = 2.7):
        self.scale = scale
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _crop_for_liveness(self, img_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
        src_h, src_w = img_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)

        scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, self.scale))
        new_w = box_w * scale
        new_h = box_h * scale
        cx = x1 + box_w / 2.0
        cy = y1 + box_h / 2.0

        left = int(max(0, cx - new_w / 2.0))
        top = int(max(0, cy - new_h / 2.0))
        right = int(min(src_w - 1, cx + new_w / 2.0))
        bottom = int(min(src_h - 1, cy + new_h / 2.0))

        crop = img_bgr[top : bottom + 1, left : right + 1]
        if crop.size == 0:
            return np.zeros((80, 80, 3), dtype=np.uint8)
        return cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)

    def predict(self, img_bgr: np.ndarray, bbox: list[float], threshold: float = 0.55) -> dict[str, Any]:
        patch = self._crop_for_liveness(img_bgr, bbox)
        # Silent-Face-Anti-Spoofing expects float32 BGR in [0, 255] NCHW
        tensor = patch.transpose(2, 0, 1)[None, ...].astype(np.float32)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        probs = _softmax(logits)
        real_prob = float(probs[1])
        is_real = real_prob >= threshold
        return {
            "is_real": is_real,
            "liveness_score": round(real_prob, 4),
            "label": "REAL" if is_real else "SPOOF",
        }


def estimate_pose_metrics(kps: np.ndarray) -> dict[str, Any]:
    """Estimate yaw, pitch, and discrete pose label from 5 facial keypoints."""
    le, re, nose, lm, rm = kps
    eye_dist = max(1.0, float(np.linalg.norm(re - le)))
    eye_mid = (le + re) / 2.0
    mouth_mid = (lm + rm) / 2.0
    eye_to_mouth = max(1.0, float(mouth_mid[1] - eye_mid[1]))

    yaw = float((nose[0] - eye_mid[0]) / eye_dist)
    pitch = float((nose[1] - eye_mid[1]) / eye_to_mouth)

    # Note: on standard non-mirrored webcam image, turning head to user's left shifts nose right (+yaw)
    if yaw > 0.17:
        pose = "KIRI"
    elif yaw < -0.17:
        pose = "KANAN"
    elif pitch < 0.43:
        pose = "ATAS"
    elif pitch > 0.65:
        pose = "BAWAH"
    else:
        pose = "DEPAN"

    return {
        "pose": pose,
        "yaw": round(yaw, 3),
        "pitch": round(pitch, 3),
    }


class FaceEngine:
    def __init__(self, models_dir: str = MODELS_DIR):
        det_path = os.path.join(models_dir, "det_500m.onnx")
        rec_path = os.path.join(models_dir, "w600k_mbf.onnx")
        fas_path = os.path.join(models_dir, "2.7_80x80_MiniFASNetV2.onnx")

        self.detector = SCRFDDetector(det_path)
        self.recognizer = ArcFaceRecognizer(rec_path)
        self.antispoof = MiniFASNetAntiSpoof(fas_path) if os.path.exists(fas_path) else None

    def analyze(
        self,
        img_bgr: np.ndarray,
        enrolled: list[dict[str, Any]],
        threshold: float = 0.40,
        margin: float = 0.05,
        check_liveness: bool = True,
        liveness_threshold: float = 0.35,
        det_thresh: float = 0.38,
        include_embedding: bool = False,
    ) -> list[dict[str, Any]]:
        detections = self.detector.detect(img_bgr, det_thresh=det_thresh)
        h, w = img_bgr.shape[:2]
        out: list[dict[str, Any]] = []

        for det in detections:
            bbox = det["bbox"]
            kps = det["kps"]
            pose_info = estimate_pose_metrics(kps)
            box_w = bbox[2] - bbox[0]
            box_h = bbox[3] - bbox[1]
            face_ratio = box_h / max(1.0, float(h))

            # Pose-Aware Guard: only truly extreme side profiles / clipped close-up
            extreme_pose = (
                abs(pose_info["yaw"]) > 0.52
                or pose_info["pitch"] > 0.78
                or pose_info["pitch"] < 0.18
            )
            too_close = face_ratio > 0.76
            pose_warning = ""
            if extreme_pose:
                pose_warning = "ARAHKAN WAJAH"
            elif too_close:
                pose_warning = "MUNDUR SEDIKIT"

            emb = self.recognizer.get_embedding(img_bgr, kps)

            # Liveness / Anti-Spoofing check:
            # Never override obvious SPOOF (<0.05), only soften borderline liveness on extreme side profiles
            if check_liveness and self.antispoof is not None:
                liveness = self.antispoof.predict(img_bgr, bbox, threshold=liveness_threshold)
                if pose_warning and not liveness["is_real"] and liveness["liveness_score"] >= 0.05:
                    liveness = {
                        "is_real": True,
                        "liveness_score": liveness["liveness_score"],
                        "label": "POSE",
                    }
            else:
                liveness = {"is_real": True, "liveness_score": 1.0, "label": "REAL"}

            # Match against multi-pose enrolled database with margin guard
            best_person = None
            best_score = -1.0
            second_score = -1.0

            for person in enrolled:
                embs = person.get("embeddings") or (
                    [person["embedding"]] if person.get("embedding") else []
                )
                if not embs:
                    continue
                scores = [float(np.dot(emb, np.asarray(e, dtype=np.float32))) for e in embs]
                person_score = max(scores)
                if person_score > best_score:
                    second_score = best_score
                    best_score = person_score
                    best_person = person
                elif person_score > second_score:
                    second_score = person_score

            # Margin check prevents flip-flopping between two similarly scored identities
            margin_ok = True
            if second_score > 0 and best_score < threshold + 0.15:
                margin_ok = (best_score - second_score) >= margin

            matched = (
                best_person is not None
                and best_score >= threshold
                and margin_ok
                and liveness["is_real"]
            )

            item: dict[str, Any] = {
                "bbox": [round(v, 1) for v in bbox],
                "bbox_norm": [
                    round(bbox[0] / w, 4),
                    round(bbox[1] / h, 4),
                    round(bbox[2] / w, 4),
                    round(bbox[3] / h, 4),
                ],
                "kps_norm": [[round(float(p[0]) / w, 4), round(float(p[1]) / h, 4)] for p in kps],
                "det_score": round(det["det_score"], 3),
                "matched": bool(matched),
                "id": best_person["id"] if matched else "-",
                "name": best_person["name"] if matched else ("SPOOF" if not liveness["is_real"] else (pose_warning or "UNKNOWN")),
                "score": round(max(0.0, best_score), 4),
                "is_real": liveness["is_real"],
                "liveness_score": liveness["liveness_score"],
                "liveness_label": liveness["label"],
                "pose": pose_info["pose"],
                "yaw": pose_info["yaw"],
                "pitch": pose_info["pitch"],
                "pose_warning": pose_warning,
                "face_ratio": round(face_ratio, 3),
            }
            if include_embedding:
                item["embedding"] = [round(float(x), 6) for x in emb]
            out.append(item)

        return out
