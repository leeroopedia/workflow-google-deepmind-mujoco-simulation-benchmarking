"""Model loading and configuration for MuJoCo benchmarks.

Handles loading MJCF XML and MJB binary model files, and optionally
configuring keyframe-based initial states for benchmarking.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import mujoco

logger = logging.getLogger(__name__)


def load_model(model_path: str) -> mujoco.MjModel:
    """Load a MuJoCo model from an XML or MJB file.

    Args:
        model_path: Path to a .xml (MJCF/URDF) or .mjb (binary) model file.

    Returns:
        Compiled MuJoCo model.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If the model fails to load or compile.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading model from %s", model_path)

    if path.suffix == ".mjb":
        model = mujoco.MjModel.from_binary_path(str(path))
    else:
        model = mujoco.MjModel.from_xml_path(str(path))

    logger.info(
        "Model loaded: nq=%d, nv=%d, nu=%d, nbody=%d",
        model.nq, model.nv, model.nu, model.nbody,
    )
    return model


def find_test_keyframe(model: mujoco.MjModel) -> Optional[int]:
    """Find the 'test' keyframe index if it exists in the model.

    The MuJoCo testspeed convention is to use a keyframe named 'test'
    as the initial state for benchmarking. This provides a known
    configuration that exercises contact dynamics.

    Args:
        model: Compiled MuJoCo model.

    Returns:
        Keyframe index (>=0) if found, None otherwise.
    """
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "test")
    if key_id >= 0:
        logger.info("Found 'test' keyframe at index %d", key_id)
        return key_id
    return None


def make_data_with_keyframe(
    model: mujoco.MjModel, keyframe_id: Optional[int] = None
) -> mujoco.MjData:
    """Create simulation data, optionally resetting to a keyframe.

    Args:
        model: Compiled MuJoCo model.
        keyframe_id: If provided, reset data to this keyframe.

    Returns:
        Initialized MjData instance.
    """
    data = mujoco.MjData(model)
    if keyframe_id is not None:
        mujoco.mj_resetDataKeyframe(model, data, keyframe_id)
        logger.debug("Reset data to keyframe %d", keyframe_id)
    return data
