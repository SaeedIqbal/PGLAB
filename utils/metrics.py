import numpy as np
from typing import Tuple, List, Optional
from scipy.ndimage import label, find_objects


class AnomalyMetrics:
    """
    A unified, object-oriented interface for computing industrial anomaly detection metrics.
    All methods are implemented from scratch with optimized principles.
    """

    @staticmethod
    def _assert_shapes(
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray
    ) -> None:
        """Validate input shapes."""
        if anomaly_maps.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch: anomaly_maps {anomaly_maps.shape} vs ground_truth {ground_truth.shape}"
            )
        if anomaly_maps.ndim not in {2, 3, 4}:
            raise ValueError("anomaly_maps must be 2D (H,W), 3D (N,H,W), or 4D (N,C,H,W)")

    @staticmethod
    def _flatten_inputs(
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Flatten inputs to (N, H*W) format."""
        if anomaly_maps.ndim == 2:
            anomaly_maps = anomaly_maps[np.newaxis, ...]
            ground_truth = ground_truth[np.newaxis, ...]
        elif anomaly_maps.ndim == 4:
            # Assume single channel: (N, 1, H, W) -> (N, H, W)
            if anomaly_maps.shape[1] == 1:
                anomaly_maps = anomaly_maps[:, 0]
                ground_truth = ground_truth[:, 0]
            else:
                raise ValueError("4D inputs must have 1 channel")

        N, H, W = anomaly_maps.shape
        return anomaly_maps.reshape(N, -1), ground_truth.reshape(N, -1)

    @staticmethod
    def auroc(
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray
    ) -> float:
        """
        Compute pixel-level AUROC.

        Args:
            anomaly_maps (np.ndarray): Predicted anomaly scores, shape (N, H, W) or (H, W)
            ground_truth (np.ndarray): Binary masks (0=normal, 1=anomaly), same shape

        Returns:
            auroc (float): AUROC score in [0, 1]
        """
        AnomalyMetrics._assert_shapes(anomaly_maps, ground_truth)
        pred, gt = AnomalyMetrics._flatten_inputs(anomaly_maps, ground_truth)

        # Flatten across all images
        pred = pred.flatten()
        gt = gt.flatten().astype(bool)

        # Sort by prediction score (descending)
        sorted_indices = np.argsort(-pred, kind='mergesort')
        pred_sorted = pred[sorted_indices]
        gt_sorted = gt[sorted_indices]

        # Compute TPR and FPR using cumulative sums
        tp = np.cumsum(gt_sorted)
        fp = np.cumsum(~gt_sorted)
        tpr = tp / tp[-1] if tp[-1] > 0 else tp
        fpr = fp / fp[-1] if fp[-1] > 0 else fp

        # Compute AUROC using trapezoidal rule
        auroc = np.trapz(tpr, fpr)
        return float(auroc)

    @staticmethod
    def pro(
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.3
    ) -> float:
        """
        Compute Per-Region Overlap (PRO) at given localization threshold.

        Args:
            anomaly_maps (np.ndarray): Predicted anomaly scores, shape (N, H, W) or (H, W)
            ground_truth (np.ndarray): Binary masks, same shape
            threshold (float): Localization threshold (default: 0.3)

        Returns:
            pro_score (float): PRO score in [0, 1]
        """
        AnomalyMetrics._assert_shapes(anomaly_maps, ground_truth)

        if anomaly_maps.ndim == 2:
            anomaly_maps = anomaly_maps[np.newaxis, ...]
            ground_truth = ground_truth[np.newaxis, ...]
        elif anomaly_maps.ndim == 4:
            if anomaly_maps.shape[1] == 1:
                anomaly_maps = anomaly_maps[:, 0]
                ground_truth = ground_truth[:, 0]
            else:
                raise ValueError("4D inputs must have 1 channel")

        total_pro = 0.0
        total_regions = 0

        for i in range(anomaly_maps.shape[0]):
            # Get connected components in ground truth
            labeled_gt, num_features = label(ground_truth[i])
            if num_features == 0:
                continue

            # Get bounding boxes of regions
            slices = find_objects(labeled_gt)
            region_ious = []

            for idx, sl in enumerate(slices):
                if sl is None:
                    continue
                # Extract region mask
                region_mask = (labeled_gt[sl] == idx + 1)
                # Extract anomaly scores for this region
                region_scores = anomaly_maps[i][sl][region_mask]
                # Compute fraction of pixels above threshold
                if region_scores.size > 0:
                    iou = np.mean(region_scores >= threshold)
                    region_ious.append(iou)

            if region_ious:
                total_pro += np.mean(region_ious)
                total_regions += 1

        return total_pro / total_regions if total_regions > 0 else 0.0

    @staticmethod
    def image_f1(
        image_scores: np.ndarray,
        image_labels: np.ndarray,
        threshold: Optional[float] = None
    ) -> float:
        """
        Compute image-level F1-score.

        Args:
            image_scores (np.ndarray): Anomaly scores per image, shape (N,)
            image_labels (np.ndarray): Binary labels per image (0=normal, 1=anomaly), shape (N,)
            threshold (float, optional): Decision threshold. If None, use optimal threshold.

        Returns:
            f1 (float): F1-score in [0, 1]
        """
        image_scores = np.asarray(image_scores).flatten()
        image_labels = np.asarray(image_labels).flatten().astype(bool)

        if threshold is None:
            # Find optimal threshold that maximizes F1
            thresholds = np.unique(image_scores)
            best_f1 = 0.0
            for t in thresholds:
                preds = image_scores >= t
                tp = np.sum(preds & image_labels)
                fp = np.sum(preds & ~image_labels)
                fn = np.sum(~preds & image_labels)
                if tp + fp == 0 or tp + fn == 0:
                    f1 = 0.0
                else:
                    precision = tp / (tp + fp)
                    recall = tp / (tp + fn)
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                best_f1 = max(best_f1, f1)
            return float(best_f1)
        else:
            preds = image_scores >= threshold
            tp = np.sum(preds & image_labels)
            fp = np.sum(preds & ~image_labels)
            fn = np.sum(~preds & image_labels)
            if tp + fp == 0 or tp + fn == 0:
                return 0.0
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            return float(f1)

    @staticmethod
    def false_alarm_rate(
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.5
    ) -> float:
        """
        Compute False Alarm Rate (FAR) on normal regions.

        Args:
            anomaly_maps (np.ndarray): Predicted anomaly scores, shape (N, H, W) or (H, W)
            ground_truth (np.ndarray): Binary masks, same shape
            threshold (float): Decision threshold (default: 0.5)

        Returns:
            far (float): False alarm rate in [0, 1]
        """
        AnomalyMetrics._assert_shapes(anomaly_maps, ground_truth)
        pred, gt = AnomalyMetrics._flatten_inputs(anomaly_maps, ground_truth)

        # Consider only normal pixels (gt == 0)
        normal_mask = (gt == 0)
        if not np.any(normal_mask):
            return 0.0

        false_alarms = (pred >= threshold) & normal_mask
        far = np.sum(false_alarms) / np.sum(normal_mask)
        return float(far)

    @classmethod
    def compute_all(
        cls,
        anomaly_maps: np.ndarray,
        ground_truth: np.ndarray,
        image_scores: Optional[np.ndarray] = None,
        image_labels: Optional[np.ndarray] = None,
        pro_threshold: float = 0.3,
        far_threshold: float = 0.5
    ) -> dict:
        """
        Compute all metrics in one call.

        Args:
            anomaly_maps: Pixel-level anomaly scores
            ground_truth: Pixel-level ground truth masks
            image_scores: Image-level anomaly scores (optional)
            image_labels: Image-level labels (optional)
            pro_threshold: PRO localization threshold
            far_threshold: FAR decision threshold

        Returns:
            metrics (dict): Dictionary of all computed metrics
        """
        metrics = {
            'auroc': cls.auroc(anomaly_maps, ground_truth),
            'pro': cls.pro(anomaly_maps, ground_truth, threshold=pro_threshold),
            'far': cls.false_alarm_rate(anomaly_maps, ground_truth, threshold=far_threshold)
        }

        if image_scores is not None and image_labels is not None:
            metrics['f1'] = cls.image_f1(image_scores, image_labels)

        return metrics