import os
import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

# Configure read-only serverless environment overrides
os.environ.setdefault("SPOOFGATE_DB_PATH", "/tmp/spoofgate.db")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from app.main import app
