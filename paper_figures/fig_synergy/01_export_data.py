"""Trial-level data for the synergy figure (SM) -> data/{emails,birds}.csv (see common/export.py)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.export import export  # noqa: E402

export(HERE / "data", kinds=("trials",))
