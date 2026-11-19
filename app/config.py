import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
LOG_FILE = DATA_DIR / "logs" / "attempts.jsonl"
STORE_DIR = DATA_DIR / "store"

UNIFIED_MODEL_PATH = MODEL_DIR / "spoofgate_unified.onnx"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
SPOOFGATE_SOTA_PATH = MODEL_DIR / "spoofgate_sota.onnx"
MINIFASNET_2_7X_PATH = MODEL_DIR / "minifasnet_2_7x.onnx"
MINIFASNET_4_0X_PATH = MODEL_DIR / "minifasnet_4_0x.onnx"
ANTISPOOF_PATH = MODEL_DIR / "antispoof.onnx"      # Dual-scale MiniFASNetV2-SE ONNX
LIVENESS_PATH = MODEL_DIR / "liveness_clf.joblib"


def _f(name, default):
    return float(os.getenv(name, default))


def _i(name, default):
    return int(os.getenv(name, default))


# frame / quality gate
MAX_WIDTH = _i("MAX_WIDTH", 640)
MIN_FACE_PX = _i("MIN_FACE_PX", 80)
MIN_BRIGHT = _f("MIN_BRIGHT", 40)
MAX_BRIGHT = _f("MAX_BRIGHT", 225)
MIN_SHARP = _f("MIN_SHARP", 15)
MAX_YAW = _f("MAX_YAW", 0.6)
MIN_GOOD_FRAMES = _i("MIN_GOOD_FRAMES", 2)

# decision thresholds (liveness thresholds are overridden by the trained model file unless set here)
T_DENY = os.getenv("T_DENY")
T_ALLOW = os.getenv("T_ALLOW")
T_DENY_DEFAULT = 0.30
T_ALLOW_DEFAULT = 0.70
ID_MATCH = _f("ID_MATCH", 0.48)   # SFace cosine threshold for genuine match
ID_MARGIN = _f("ID_MARGIN", 0.08) # SFace top-1 vs top-2 discrimination margin for open-set 1:N
ID_UNSURE = _f("ID_UNSURE", 0.35)

# abuse protection
LOCK_FAILS = _i("LOCK_FAILS", 5)
LOCK_WINDOW_S = _i("LOCK_WINDOW_S", 180)
LOCK_SECONDS = _i("LOCK_SECONDS", 300)
MAX_RETRIES = _i("MAX_RETRIES", 3)

# Security & Keys
KEYS_DIR = Path(os.getenv("KEYS_DIR", str(ROOT.parent / ".keys")))
KEYS_DIR.mkdir(parents=True, exist_ok=True)
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "hid-2026")
DEMO_MODE = os.getenv("DEMO_MODE", "1") == "1"

# CORS Configuration (Restricted in production; override via CORS_ORIGINS)
_cors_env = os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000")
CORS_ORIGINS = [o.strip() for o in _cors_env.split(",") if o.strip()]
if DEMO_MODE and "*" not in CORS_ORIGINS:
    CORS_ORIGINS.append("*")

# Request Limits
MAX_FRAMES_PER_REQUEST = _i("MAX_FRAMES_PER_REQUEST", 10)
MAX_FRAME_BYTES = _i("MAX_FRAME_BYTES", 2_000_000)  # 2MB max per frame

# Local ONNX Anti-Spoof (PAD) Configuration
ANTISPOOF_SCALE = _f("ANTISPOOF_SCALE", 2.7)  # Primary scale factor (2.7x captures skin pores & moire)
ANTISPOOF_SCALE_SECONDARY = _f("ANTISPOOF_SCALE_SECONDARY", 4.0)  # Secondary scale factor (4.0x captures bezels & paper edges)
ANTISPOOF_NORM = os.getenv("ANTISPOOF_NORM", "standard")   # "standard" (ImageNet), "unit" (0..1), "minifasnet"
ANTISPOOF_COLOR = os.getenv("ANTISPOOF_COLOR", "rgb")  # "rgb" (default) or "bgr"
ANTISPOOF_REAL_INDEX = _i("ANTISPOOF_REAL_INDEX", 1)   # Class index for genuine live (1 = Live, 0 = Spoof)
