"""GPU-accelerated MuJoCo (MJX) simulation benchmark.

Runs batched parallel rollouts using MuJoCo XLA (MJX) on GPU/TPU.
Measures JIT compilation time and execution throughput.

Reference: mjx/mujoco/mjx/testspeed.py and mjx/mujoco/mjx/_src/test_util.py
"""

import logging
import time
from typing import Optional

import mujoco

from src.models.loader import load_model
from src.utils.reporting import MJXBenchmarkResult

logger = logging.getLogger(__name__)


def _check_mjx_available() -> bool:
    """Check if MJX and JAX are available."""
    try:
        import jax  # noqa: F401
        from mujoco import mjx  # noqa: F401
        return True
    except ImportError:
        return False


class MJXBenchmark:
    """Benchmark MuJoCo simulation on GPU via MJX.

    Uses JAX's jit, vmap, and pmap to run batched parallel physics
    rollouts on GPU/TPU hardware. Measures both JIT compilation
    overhead and steady-state execution throughput.

    Args:
        model_path: Path to MuJoCo model file (.xml or .mjb).
        nstep: Number of simulation steps per rollout.
        batch_size: Number of parallel rollouts.
        unroll_steps: Loop unroll length for XLA compilation.
        solver: Constraint solver ("cg" or "newton").
        iterations: Number of solver iterations.
        ls_iterations: Number of linesearch iterations.
    """

    def __init__(
        self,
        model_path: str,
        nstep: int = 1000,
        batch_size: int = 1024,
        unroll_steps: int = 1,
        solver: str = "cg",
        iterations: int = 1,
        ls_iterations: int = 4,
    ):
        self.model_path = model_path
        self.nstep = nstep
        self.batch_size = batch_size
        self.unroll_steps = unroll_steps
        self.solver = solver
        self.iterations = iterations
        self.ls_iterations = ls_iterations

    def run(self) -> MJXBenchmarkResult:
        """Execute the MJX GPU benchmark workflow.

        Steps:
            1. Load model on CPU
            2. Configure solver and transfer to GPU
            3. Create batched data on device
            4. JIT-compile and execute rollouts
            5. Return performance metrics

        Returns:
            MJXBenchmarkResult with JIT time, run time, and throughput.

        Raises:
            ImportError: If JAX or MJX packages are not installed.
        """
        if not _check_mjx_available():
            raise ImportError(
                "MJX benchmarking requires 'jax' and 'mujoco-mjx'. "
                "Install with: pip install -r requirements-gpu.txt"
            )

        import jax
        from mujoco import mjx
        from mujoco.mjx._src import forward as mjx_forward
        from mujoco.mjx._src import io as mjx_io

        # Step 1: Load model on CPU
        model = load_model(self.model_path)

        # Step 2: Configure solver
        solver_map = {
            "cg": mujoco.mjtSolver.mjSOL_CG,
            "newton": mujoco.mjtSolver.mjSOL_NEWTON,
        }
        if self.solver.lower() not in solver_map:
            raise ValueError(
                f"Unknown solver '{self.solver}'. Use 'cg' or 'newton'."
            )
        model.opt.solver = solver_map[self.solver.lower()]
        model.opt.iterations = self.iterations
        model.opt.ls_iterations = self.ls_iterations

        logger.info(
            "MJX benchmark: %d steps x %d batch, solver=%s",
            self.nstep, self.batch_size, self.solver,
        )

        # Transfer model to device
        mx = mjx_io.put_model(model)

        # Step 3: Create batched data with random initial velocities
        @jax.pmap
        def init(key):
            key = jax.random.split(key, self.batch_size // jax.device_count())

            @jax.vmap
            def random_init(key):
                d = mjx_io.make_data(mx)
                qvel = 0.01 * jax.random.normal(key, shape=(mx.nv,))
                d = d.replace(qvel=qvel)
                return d

            return random_init(key)

        key = jax.random.split(jax.random.key(0), jax.device_count())
        dx = init(key)
        jax.block_until_ready(dx)

        # Step 4: Define unrolled step function
        nstep = self.nstep
        unroll = self.unroll_steps

        @jax.pmap
        def rollout(d):
            @jax.vmap
            def step(d, _):
                d = mjx_forward.step(mx, d)
                return d, None

            d, _ = jax.lax.scan(step, d, None, length=nstep, unroll=unroll)
            return d

        # Measure JIT compilation time
        logger.info("JIT-compiling rollout function...")
        jit_start = time.perf_counter()
        compiled_fn = rollout.lower(dx).compile()
        jit_time = time.perf_counter() - jit_start
        logger.info("JIT compilation: %.2f s", jit_time)

        # Measure execution time
        logger.info("Running benchmark rollout...")
        run_start = time.perf_counter()
        result = compiled_fn(dx)
        jax.block_until_ready(result)
        run_time = time.perf_counter() - run_start

        total_steps = self.nstep * self.batch_size
        logger.info(
            "Benchmark complete: %.0f steps/sec",
            total_steps / run_time,
        )

        return MJXBenchmarkResult(
            nstep=self.nstep,
            batch_size=self.batch_size,
            timestep=model.opt.timestep,
            jit_time=jit_time,
            run_time=run_time,
            total_steps=total_steps,
        )
