"""SlotWorld on 3D scenes: voxel grids of the 3D World Simulator tasks (paper, Sec. "Extension to 3D world modeling").

Run every entry point from ``slotworld/`` as a module, e.g. ``python -m voxel3d.train --recipe configs/voxel3d/cloth.yaml``.
"""

import pathlib
import sys

# Same import layout as main.py: slotworld/ (lib, modules, tools) on the path.
_SA_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_SA_DIR) not in sys.path:
    sys.path.insert(0, str(_SA_DIR))
