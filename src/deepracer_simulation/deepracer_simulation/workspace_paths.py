"""Repository-relative locations, independent of where the repository is cloned.

PKG_SRC_DIR  : src/deepracer_simulation (meshes/, models/, worlds/, urdf/).
REPO_ROOT    : repository root (contains dreamerv3/ and src/).
DREAMER_ROOT : vendored DreamerV3; override with $DREAMER_ROOT.
RUNS_ROOT    : default root for training and evaluation outputs; override with
               $DEEPRACER_RUNS_ROOT.

The scripts are run from the source tree (python3 src/deepracer_simulation/
deepracer_simulation/<script>.py), so these paths are derived from this file.
"""
import os
from pathlib import Path

PKG_SRC_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_SRC_DIR.parents[1]
DREAMER_ROOT = Path(os.environ.get('DREAMER_ROOT', REPO_ROOT / 'dreamerv3'))
RUNS_ROOT = Path(os.environ.get('DEEPRACER_RUNS_ROOT', REPO_ROOT / 'runs'))


def resolve_run_path(path) -> Path:
    """Keep absolute paths; resolve relative ones against RUNS_ROOT."""
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else RUNS_ROOT / p
