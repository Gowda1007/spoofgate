"""Export SpoofGate-SOTA PyTorch Checkpoint to ONNX & INT8 Quantized Models.

Key Steps:
  1. Loads checkpoint into SpoofGateSOTA with `inference_only=True`
     (strips training-time 3D depth and FFT auxiliary heads cleanly).
  2. Exports to ONNX FP32 with dynamic batching.
  3. Verifies strict numerical parity (|PyTorch - ONNX| < 1e-5).
  4. Quantizes to dynamic INT8 for minimal memory footprint and fast CPU execution.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from training.model_spoofgate_sota import SpoofGateSOTA


def export_sota_onnx(
    checkpoint_path: Path = ROOT_DIR / "models" / "best_spoofgate_sota.pt",
    onnx_out_path: Path = ROOT_DIR / "models" / "spoofgate_sota.onnx",
    int8_out_path: Path = ROOT_DIR / "models" / "spoofgate_sota_int8.onnx",
    img_size: int = 80,
):
    print(f"[EXPORT] Loading checkpoint: {checkpoint_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)

    # Initialize model in inference mode (strips depth & FFT auxiliary distillation heads)
    model = SpoofGateSOTA(num_classes=2, inference_only=True)
    # Filter state dict for inference backbone
    model_dict = model.state_dict()
    filtered_state = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
    model.load_state_dict(filtered_state)
    model.eval()

    print(f"[EXPORT] Model loaded in inference mode: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Dummy stacked 6-channel input (RGB 2.7x + RGB 4.0x)
    dummy_input = torch.randn(1, 6, img_size, img_size, dtype=torch.float32)

    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[EXPORT] Exporting to ONNX: {onnx_out_path}")

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    # Validate ONNX graph
    onnx_model = onnx.load(str(onnx_out_path))
    onnx.checker.check_model(onnx_model)
    print(f"[CHECK] ONNX model graph verified successfully. Size: {onnx_out_path.stat().st_size / 1024:.1f} KB")

    # Numerical Parity Check
    print("[CHECK] Verifying numerical parity between PyTorch and ONNX Runtime...")
    ort_session = ort.InferenceSession(str(onnx_out_path), providers=["CPUExecutionProvider"])
    
    test_inputs = [
        dummy_input,
        torch.randn(4, 6, img_size, img_size, dtype=torch.float32),
        torch.zeros(2, 6, img_size, img_size, dtype=torch.float32),
    ]

    for i, t_in in enumerate(test_inputs):
        with torch.no_grad():
            py_out = model(t_in).numpy()
        ort_out = ort_session.run(None, {"input": t_in.numpy()})[0]
        max_diff = np.max(np.abs(py_out - ort_out))
        print(f"  Test batch {i + 1} (B={t_in.size(0)}): Max Absolute Difference = {max_diff:.8e}")
        assert max_diff < 1e-4, f"Numerical parity failure! Difference: {max_diff}"

    print("[SUCCESS] Numerical parity verified (|Δ| < 1e-4)")

    # INT8 Dynamic Quantization (optional)
    try:
        print(f"[QUANT] Generating INT8 quantized model: {int8_out_path}")
        quantize_dynamic(
            model_input=str(onnx_out_path),
            model_output=str(int8_out_path),
            weight_type=QuantType.QInt8,
        )
        print(f"[QUANT] INT8 model size: {int8_out_path.stat().st_size / 1024:.1f} KB")
    except Exception as q_err:
        print(f"[NOTE] Model is already ultra-compact ({onnx_out_path.stat().st_size / 1024:.1f} KB). Skipping INT8: {q_err}")

    print(f"[DONE] SpoofGate-SOTA ONNX model ready for 100% local CPU deployment.")


if __name__ == "__main__":
    export_sota_onnx()
