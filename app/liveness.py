"""Dual-Scale MiniFASNetV2-SE Liveness Scoring Service.

Zero external joblib/scikit-learn dependencies.
Scores real-time biometric presentation frames based on dual-scale ONNX inference
and temporal consistency.
"""

from typing import Dict, Any, Optional
import numpy as np

from . import config


class LivenessModel:
    """Production Dual-Scale MiniFASNetV2-SE Liveness Model."""

    def __init__(self, antispoof=None):
        self.antispoof = antispoof
        self.trained = True
        self.t_deny = float(config.T_DENY) if config.T_DENY else config.T_DENY_DEFAULT
        self.t_allow = float(config.T_ALLOW) if config.T_ALLOW else config.T_ALLOW_DEFAULT
        self.status = "ready (Dual-Scale MiniFASNetV2-SE)"

    def set_antispoof(self, antispoof):
        self.antispoof = antispoof

    def score(self, feats: Dict[str, Any]) -> float:
        """Returns P(Live) in [0.0, 1.0].
        Computes calibrated live probability from Dual-Scale MiniFASNetV2-SE inference
        penalized by planar homography residual checks for flat screens/photos.
        """
        # Primary signal from MiniFASNet ONNX
        p_live = float(feats.get("antispoof_mean", 0.0))

        # Check for frozen static photo (zero micro-motion across burst)
        # Only penalize if the primary texture score is not already high-confidence live
        if feats.get("is_frozen_static", 0.0) > 0.5 and p_live < 0.65:
            p_live = min(p_live, 0.20)

        # Planar surface penalty only when there is significant head/camera motion across frames
        # (flat printed paper or screens moved in front of the camera fit a 2D homography perfectly)
        shift = float(feats.get("t_shift_mean", 0.0))
        parallax = float(feats.get("planar_parallax_err", 0.0))
        if shift > 0.04 and 0.0 < parallax < 0.6:
            p_live = min(p_live, 0.25)

        return float(np.clip(p_live, 0.0, 1.0))

    def predict_prob(self, feats: Dict[str, Any]) -> float:
        return self.score(feats)
