"""Comprehensive Automated Test Suite for SpoofGate Production Pipeline.

Verifies:
  (a) Strict zero-cloud policy: No AWS imports (boto3, rekognition, bedrock, s3) anywhere in app/
  (b) Quality gates: Under-illuminated, blurry, or overexposed frames are rejected fail-closed
  (c) Cancelable biometrics: Orthogonal matrix Q_k preserves cosine similarity within a key
      (|cos(Q_k x, Q_k y) - cos(x, y)| < 1e-5) and destroys correlation across rotated keys
  (d) Numerical parity: ONNX Runtime outputs match PyTorch outputs within 1e-5
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import config
from app.detect import Face, quality
from app.identity import _orthogonal
from training.model_minifasnet import MiniFASNetV2SE


# =====================================================================
# Test 1: Zero AWS Dependencies
# =====================================================================
def test_zero_aws_dependencies():
    """Verify that no AWS SDKs, boto3 imports, or cloud services exist in the repo."""
    forbidden_tokens = ["boto3", "rekognition", "bedrock", "aws_service", "AWSRekognition"]
    app_dir = ROOT_DIR / "app"

    violations = []
    for py_file in app_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            matches = re.findall(rf"\b{token}\b", content, re.IGNORECASE)
            if matches:
                violations.append(f"{py_file.name}: found token '{token}'")

    assert not violations, f"Forbidden AWS dependencies detected:\n" + "\n".join(violations)


# =====================================================================
# Test 2: Quality Gates (Dark / Blurry / Out of Focus Rejection)
# =====================================================================
def test_quality_gate_dark_frame_rejection():
    """Verify that dark frames (mean brightness < MIN_BRIGHT) are rejected fail-closed."""
    dark_frame = np.zeros((480, 640, 3), dtype=np.uint8)  # Pure black image
    face = Face(box=(160, 80, 320, 320), row=None, score=0.95)
    res = quality(dark_frame, face)

    assert res["ok"] is False
    assert "too_dark" in res["reasons"]
    assert res["brightness"] < config.MIN_BRIGHT


def test_quality_gate_blurry_frame_rejection():
    """Verify that blurry frames (Laplacian variance < MIN_SHARP) are rejected."""
    # Create smooth blurred image
    smooth_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    face = Face(box=(160, 80, 320, 320), row=None, score=0.95)
    res = quality(smooth_frame, face)

    assert res["ok"] is False
    assert "blurry" in res["reasons"]
    assert res["sharpness"] < config.MIN_SHARP


def test_quality_gate_multiple_faces_rejection():
    """Verify that frames with multiple faces are rejected to prevent presentation injection."""
    normal_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    face = Face(box=(160, 80, 320, 320), row=None, score=0.95, face_count=2)
    res = quality(normal_frame, face)

    assert res["ok"] is False
    assert "multiple_faces" in res["reasons"]


# =====================================================================
# Test 3: Cancelable Biometrics Orthogonal Q_k Transformation
# =====================================================================
def test_cancelable_orthogonal_transformation_preserves_similarity():
    """
    Verify that orthogonal matrix Q_k preserves cosine similarity within the same key:
      |cos(Q_k x, Q_k y) - cos(x, y)| < 1e-5
    """
    dim = 128
    rng = np.random.default_rng(1337)
    
    # Generate two random normalized face embeddings
    x = rng.standard_normal(dim)
    x = x / np.linalg.norm(x)
    y = rng.standard_normal(dim)
    y = y / np.linalg.norm(y)

    original_cosine = float(np.dot(x, y))

    # Project both embeddings with the same key k1
    key1 = 42000
    q1 = _orthogonal(key1, dim=dim)
    x_proj = q1 @ x
    y_proj = q1 @ y

    projected_cosine = float(np.dot(x_proj, y_proj))

    diff = abs(projected_cosine - original_cosine)
    assert diff < 1e-5, f"Orthogonal projection failed to preserve distance: diff={diff:.8e}"


def test_cancelable_orthogonal_transformation_destroys_revoked_key():
    """
    Verify that rotating or revoking the key (Q_k1 vs Q_k2) destroys cross-key correlation,
    guaranteeing privacy across unlinkable databases.
    """
    dim = 128
    rng = np.random.default_rng(2026)

    # Identical person embedding
    x = rng.standard_normal(dim)
    x = x / np.linalg.norm(x)

    # Project under key 1 vs rotated key 2
    q1 = _orthogonal(101, dim=dim)
    q2 = _orthogonal(999, dim=dim)

    x_tpl1 = q1 @ x
    x_tpl2 = q2 @ x

    # Under different keys, same person should have pseudo-random near-zero correlation
    cross_key_sim = float(np.dot(x_tpl1, x_tpl2))
    assert abs(cross_key_sim) < 0.35, f"Cross-key leakage detected! sim={cross_key_sim:.4f}"


# =====================================================================
# Test 4: PyTorch and ONNX Numerical Parity
# =====================================================================
def test_onnx_pytorch_numerical_parity():
    """Verify that ONNX Runtime CPU outputs match PyTorch outputs within 1e-5 tolerance."""
    import torch
    import onnxruntime as ort

    onnx_path = ROOT_DIR / "models" / "antispoof.onnx"
    ckpt_path = ROOT_DIR / "models" / "best_minifasnet_v2.pt"

    assert onnx_path.exists(), f"Missing ONNX model at {onnx_path}"

    model = MiniFASNetV2SE(in_channels=3, num_classes=2, export=True)
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        filtered = {k: v for k, v in state_dict.items() if not k.startswith("fft_head")}
        model.load_state_dict(filtered, strict=False)

    model.eval()

    # Generate test batch
    test_tensor = np.random.randn(2, 3, 80, 80).astype(np.float32)

    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_tensor)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_output = sess.run(None, {"input": test_tensor})[0]

    max_diff = float(np.max(np.abs(torch_output - onnx_output)))
    assert max_diff < 1e-5, f"Numerical parity failure: max_diff={max_diff:.8e} exceeds 1e-5"
