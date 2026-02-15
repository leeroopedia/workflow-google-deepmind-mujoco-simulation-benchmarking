"""CPU-based MuJoCo simulation benchmark.

Runs simulation rollouts using the native MuJoCo C engine through
Python bindings. Supports multi-threaded independent rollouts via
Python's threading module.

Reference: sample/testspeed.cc
"""

import logging
import threading
import time
from typing import Optional

import mujoco
import numpy as np

from src.models.loader import find_test_keyframe, load_model, make_data_with_keyframe
from src.utils.noise import generate_ctrl_noise
from src.utils.reporting import CPUBenchmarkResult

logger = logging.getLogger(__name__)


class CPUBenchmark:
    """Benchmark MuJoCo simulation on CPU.

    Measures steps/second, realtime factor, solver iterations,
    contact/constraint counts, and memory usage for the native
    MuJoCo C engine running through Python bindings.

    Args:
        model_path: Path to MuJoCo model file (.xml or .mjb).
        nstep: Number of simulation steps per rollout.
        nthread: Number of parallel rollout threads.
        npoolthread: Engine-internal thread pool size (0 = disabled).
        ctrl_noise_std: Control noise amplitude [0, 1].
        ctrl_noise_rate: Noise convergence rate [0, 1].
    """

    def __init__(
        self,
        model_path: str,
        nstep: int = 10000,
        nthread: int = 1,
        npoolthread: int = 0,
        ctrl_noise_std: float = 0.01,
        ctrl_noise_rate: float = 0.1,
    ):
        self.model_path = model_path
        self.nstep = nstep
        self.nthread = max(1, nthread)
        self.npoolthread = npoolthread
        self.ctrl_noise_std = ctrl_noise_std
        self.ctrl_noise_rate = ctrl_noise_rate

        self._model: Optional[mujoco.MjModel] = None
        self._keyframe_id: Optional[int] = None

    def run(self) -> CPUBenchmarkResult:
        """Execute the full CPU benchmark workflow.

        Steps:
            1. Load model and find test keyframe
            2. Allocate per-thread simulation data
            3. Generate deterministic control sequence
            4. Execute benchmark rollouts (parallel if nthread > 1)
            5. Collect and return performance metrics

        Returns:
            CPUBenchmarkResult with timing and statistics.
        """
        # Step 1: Load model
        self._model = load_model(self.model_path)
        self._keyframe_id = find_test_keyframe(self._model)

        # Step 2: Allocate per-thread data
        data_list = []
        for i in range(self.nthread):
            d = make_data_with_keyframe(self._model, self._keyframe_id)
            data_list.append(d)
            logger.debug("Allocated data for thread %d", i)

        # Step 3: Generate control sequence
        ctrl = generate_ctrl_noise(
            self._model,
            self.nstep,
            self.ctrl_noise_std,
            self.ctrl_noise_rate,
            self._keyframe_id,
        )

        # Step 4: Execute rollouts
        logger.info(
            "Starting benchmark: %d steps x %d threads", self.nstep, self.nthread
        )

        # Per-thread result storage
        sim_times = [0.0] * self.nthread
        contact_counts = [0] * self.nthread
        constraint_counts = [0] * self.nthread
        solver_iters = [0.0] * self.nthread

        def _run_thread(thread_id: int) -> None:
            """Run a single benchmark rollout."""
            model = self._model
            data = data_list[thread_id]
            n_contacts = 0
            n_constraints = 0
            n_iterations = 0.0

            start = time.perf_counter()
            for step in range(self.nstep):
                # Inject control noise
                if model.nu > 0:
                    data.ctrl[:] = ctrl[step]

                # Advance simulation
                mujoco.mj_step(model, data)

                # Accumulate statistics
                n_contacts += data.ncon
                n_constraints += data.nefc
                n_iterations += data.solver_niter[0]

            elapsed = time.perf_counter() - start

            sim_times[thread_id] = elapsed
            contact_counts[thread_id] = n_contacts
            constraint_counts[thread_id] = n_constraints
            solver_iters[thread_id] = n_iterations

        if self.nthread == 1:
            _run_thread(0)
        else:
            threads = []
            for tid in range(self.nthread):
                t = threading.Thread(target=_run_thread, args=(tid,))
                threads.append(t)
                t.start()
            for t in threads:
                t.join()

        # Step 5: Collect results
        solver_names = {0: "PGS", 1: "CG", 2: "Newton"}
        solver_name = solver_names.get(self._model.opt.solver, "Unknown")

        d0 = data_list[0]
        arena_usage = d0.maxuse_arena / max(d0.narena, 1)

        result = CPUBenchmarkResult(
            nstep=self.nstep,
            nthread=self.nthread,
            npoolthread=self.npoolthread,
            timestep=self._model.opt.timestep,
            nv=self._model.nv,
            sim_times=sim_times,
            contacts=contact_counts,
            constraints=constraint_counts,
            solver_iterations=solver_iters,
            solver_name=solver_name,
            arena_usage_frac=arena_usage,
            arena_bytes=d0.narena,
        )

        logger.info(
            "Benchmark complete: %.0f steps/sec (thread 0)",
            self.nstep / sim_times[0],
        )
        return result
