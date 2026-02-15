#!/usr/bin/env python3
"""Run GPU-accelerated MuJoCo (MJX) simulation benchmark.

Measures GPU throughput of batched parallel physics rollouts using
MuJoCo XLA (MJX) with JAX. Reports JIT compilation time and
steady-state simulation performance.

Usage:
    python scripts/run_mjx_benchmark.py model.xml
    python scripts/run_mjx_benchmark.py model.xml --batch-size 2048 --solver newton
    python scripts/run_mjx_benchmark.py --help

Examples:
    # Basic MJX benchmark with defaults (1000 steps, 1024 batch)
    python scripts/run_mjx_benchmark.py path/to/humanoid.xml

    # Larger batch with Newton solver
    python scripts/run_mjx_benchmark.py path/to/model.xml --batch-size 4096 --solver newton

Prerequisites:
    pip install -r requirements-gpu.txt
    Requires a CUDA-capable GPU with JAX GPU support.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarks.mjx_benchmark import MJXBenchmark
from src.utils.reporting import format_mjx_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model",
        help="Path to MuJoCo model file (.xml or .mjb)",
    )
    parser.add_argument(
        "--nstep", type=int, default=1000,
        help="Number of simulation steps per rollout (default: 1000)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1024,
        help="Number of parallel rollouts (default: 1024)",
    )
    parser.add_argument(
        "--unroll-steps", type=int, default=1,
        help="XLA loop unroll length (default: 1)",
    )
    parser.add_argument(
        "--solver", type=str, default="cg", choices=["cg", "newton"],
        help="Constraint solver (default: cg)",
    )
    parser.add_argument(
        "--iterations", type=int, default=1,
        help="Number of solver iterations (default: 1)",
    )
    parser.add_argument(
        "--ls-iterations", type=int, default=4,
        help="Number of linesearch iterations (default: 4)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (overrides defaults, CLI overrides config)",
    )
    args = parser.parse_args()

    # Load config if provided
    nstep = args.nstep
    batch_size = args.batch_size
    unroll_steps = args.unroll_steps
    solver = args.solver
    iterations = args.iterations
    ls_iterations = args.ls_iterations

    if args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        mjx_cfg = config.get("mjx", {})
        nstep = mjx_cfg.get("nstep", nstep)
        batch_size = mjx_cfg.get("batch_size", batch_size)
        unroll_steps = mjx_cfg.get("unroll_steps", unroll_steps)
        solver = mjx_cfg.get("solver", solver)
        iterations = mjx_cfg.get("iterations", iterations)
        ls_iterations = mjx_cfg.get("ls_iterations", ls_iterations)

    benchmark = MJXBenchmark(
        model_path=args.model,
        nstep=nstep,
        batch_size=batch_size,
        unroll_steps=unroll_steps,
        solver=solver,
        iterations=iterations,
        ls_iterations=ls_iterations,
    )

    result = benchmark.run()
    print(format_mjx_report(result))


if __name__ == "__main__":
    main()
