"""Performance metric formatting and reporting.

Produces human-readable benchmark summaries matching the output format
of MuJoCo's testspeed utility.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CPUBenchmarkResult:
    """Results from a CPU benchmark run."""
    nstep: int
    nthread: int
    npoolthread: int
    timestep: float
    nv: int                      # Degrees of freedom
    sim_times: List[float]       # Per-thread simulation time (seconds)
    contacts: List[int]          # Per-thread total contacts
    constraints: List[int]       # Per-thread total constraints
    solver_iterations: List[float]  # Per-thread total solver iterations
    solver_name: str
    arena_usage_frac: float      # Fraction of arena memory used
    arena_bytes: int             # Total arena size in bytes


@dataclass
class MJXBenchmarkResult:
    """Results from an MJX (GPU) benchmark run."""
    nstep: int
    batch_size: int
    timestep: float
    jit_time: float   # JIT compilation time (seconds)
    run_time: float   # Execution time (seconds)
    total_steps: int


def _format_bytes(nbytes: int) -> str:
    """Format byte count as human-readable string."""
    if nbytes >= 1 << 30:
        return f"{nbytes / (1 << 30):.1f} GB"
    if nbytes >= 1 << 20:
        return f"{nbytes / (1 << 20):.1f} MB"
    if nbytes >= 1 << 10:
        return f"{nbytes / (1 << 10):.1f} KB"
    return f"{nbytes} B"


def format_cpu_report(result: CPUBenchmarkResult) -> str:
    """Format CPU benchmark results as a human-readable report.

    Matches the output format of MuJoCo's sample/testspeed.cc.

    Args:
        result: CPU benchmark result data.

    Returns:
        Formatted multi-line string report.
    """
    lines = []

    # Header
    precision = "double" if result.timestep > 0 else "double"
    thread_str = " per thread" if result.nthread > 1 else ""
    lines.append(
        f"\nRolling out {result.nstep} steps{thread_str} "
        f"at dt = {result.timestep:g}, using {precision} precision"
    )
    if result.npoolthread > 1:
        lines.append(f", using {result.npoolthread} pool threads")
    lines.append("...\n")

    # Multi-thread summary
    if result.nthread > 1:
        total_time = max(result.sim_times)
        total_steps = result.nstep * result.nthread
        lines.append(f"Summary for all {result.nthread} threads\n")
        lines.append(f" Total simulation time  : {total_time:.2f} s")
        lines.append(
            f" Total steps per second : {total_steps / total_time:.0f}"
        )
        lines.append(
            f" Total realtime factor  : "
            f"{total_steps * result.timestep / total_time:.2f} x"
        )
        lines.append(
            f" Total time per step    : "
            f"{1e6 * total_time / total_steps:.1f} \u00b5s\n"
        )
        lines.append("Details for thread 0\n")

    # Thread 0 details
    t0 = result.sim_times[0]
    nstep = result.nstep
    lines.append(f" Simulation time      : {t0:.2f} s")
    lines.append(f" Steps per second     : {nstep / t0:.0f}")
    lines.append(
        f" Realtime factor      : "
        f"{nstep * result.timestep / t0:.2f} x"
    )
    lines.append(f" Time per step        : {1e6 * t0 / nstep:.1f} \u00b5s\n")

    # Solver stats
    avg_iter = result.solver_iterations[0] / nstep if nstep > 0 else 0
    avg_contacts = result.contacts[0] / nstep if nstep > 0 else 0
    avg_constraints = result.constraints[0] / nstep if nstep > 0 else 0

    lines.append(
        f" {result.solver_name} iters / step  : {avg_iter:.2f}"
    )
    lines.append(f" Contacts / step      : {avg_contacts:.2f}")
    lines.append(f" Constraints / step   : {avg_constraints:.2f}")
    lines.append(f" Degrees of freedom   : {result.nv}")
    lines.append(
        f" Dynamic memory usage : {100 * result.arena_usage_frac:.1f}% "
        f"of {_format_bytes(result.arena_bytes)}"
    )

    return "\n".join(lines)


def format_mjx_report(result: MJXBenchmarkResult) -> str:
    """Format MJX benchmark results as a human-readable report.

    Matches the output format of MuJoCo's mjx/testspeed.py.

    Args:
        result: MJX benchmark result data.

    Returns:
        Formatted multi-line string report.
    """
    lines = []

    lines.append(
        f"\nRolling out {result.nstep} steps "
        f"at dt = {result.timestep:.3f}..."
    )
    lines.append(
        f"\nSummary for {result.batch_size} parallel rollouts\n"
    )
    lines.append(f" Total JIT time        : {result.jit_time:.2f} s")
    lines.append(f" Total simulation time  : {result.run_time:.2f} s")
    lines.append(
        f" Total steps per second : "
        f"{result.total_steps / result.run_time:.0f}"
    )
    lines.append(
        f" Total realtime factor  : "
        f"{result.total_steps * result.timestep / result.run_time:.2f} x"
    )
    lines.append(
        f" Total time per step    : "
        f"{1e6 * result.run_time / result.total_steps:.2f} \u00b5s"
    )

    return "\n".join(lines)
