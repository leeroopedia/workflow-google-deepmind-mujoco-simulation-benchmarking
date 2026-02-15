"""Control noise generation for benchmarking.

Implements an Ornstein-Uhlenbeck process with Halton quasi-random
sequences to produce deterministic, smooth control signals that
exercise contact dynamics during benchmark rollouts.

Reference: sample/testspeed.cc CtrlNoise function.
"""

import logging
import math
from typing import Optional

import mujoco
import numpy as np

logger = logging.getLogger(__name__)

# First 512 prime numbers for Halton sequence bases
_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
           59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113]


def _halton(index: int, base: int) -> float:
    """Compute the Halton quasi-random sequence value.

    Produces a low-discrepancy value in [0, 1) for the given index
    and prime base. Matches mju_Halton from MuJoCo.

    Args:
        index: Sequence index (non-negative).
        base: Prime base for the sequence.

    Returns:
        Quasi-random value in [0, 1).
    """
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def generate_ctrl_noise(
    model: mujoco.MjModel,
    nstep: int,
    ctrl_noise_std: float = 0.01,
    ctrl_noise_rate: float = 0.1,
    keyframe_id: Optional[int] = None,
) -> np.ndarray:
    """Generate a deterministic pseudo-random control sequence.

    Uses an Ornstein-Uhlenbeck process with Halton quasi-random
    sequences. The controls converge toward the keyframe midpoint
    (or actuator range midpoint) at the specified rate, with noise
    added from the Halton sequence.

    Args:
        model: MuJoCo model (used for actuator count and limits).
        nstep: Number of simulation steps to generate controls for.
        ctrl_noise_std: Noise amplitude, clipped to [0, 1].
        ctrl_noise_rate: Rate of convergence to midpoint, clipped to [0, 1].
        keyframe_id: If provided, use keyframe controls as midpoint.

    Returns:
        Array of shape (nstep, nu) with pre-generated control signals.
    """
    nu = model.nu
    if nu == 0:
        logger.warning("Model has no actuators, returning empty control array")
        return np.zeros((nstep, 0))

    ctrl_noise_std = np.clip(ctrl_noise_std, 0.0, 1.0)
    ctrl_noise_rate = np.clip(ctrl_noise_rate, 0.0, 1.0)

    # Ornstein-Uhlenbeck discrete-time parameters
    rate = math.exp(-model.opt.timestep / max(ctrl_noise_rate, 1e-10))
    scale = ctrl_noise_std * math.sqrt(max(1.0 - rate * rate, 0.0))

    ctrl = np.zeros((nstep, nu))

    for step in range(nstep):
        for i in range(nu):
            midpoint = 0.0
            halfrange = 1.0

            # Use actuator control range if limited
            if model.actuator_ctrllimited[i]:
                low = model.actuator_ctrlrange[i, 0]
                high = model.actuator_ctrlrange[i, 1]
                midpoint = 0.5 * (high + low)
                halfrange = 0.5 * (high - low)

            # Override midpoint with keyframe control if provided
            if keyframe_id is not None and keyframe_id >= 0:
                midpoint = model.key_ctrl[keyframe_id, i]

            # Exponential convergence to midpoint
            if step > 0:
                c = rate * ctrl[step - 1, i] + (1 - rate) * midpoint
            else:
                c = midpoint

            # Add Halton quasi-random noise
            base = _PRIMES[min(i, len(_PRIMES) - 1)]
            c += scale * halfrange * (2 * _halton(step, base) - 1)

            # Clip to range if limited
            if model.actuator_ctrllimited[i]:
                c = np.clip(c, model.actuator_ctrlrange[i, 0],
                            model.actuator_ctrlrange[i, 1])

            ctrl[step, i] = c

    logger.info(
        "Generated control sequence: %d steps x %d actuators", nstep, nu
    )
    return ctrl
