#!/usr/bin/env python3
"""Compare simulation performance across CPU and MJX backends.

Runs benchmarks on both the native CPU engine and MJX GPU backend
for the same model and prints a side-by-side comparison.

Usage:
    python scripts/compare_backends.py model.xml
    python scripts/compare_backends.py model.xml --cpu-nstep 5000 --mjx-nstep 1000
    python scripts/compare_backends.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarks.cpu_benchmark import CPUBenchmark
from src.utils.reporting import format_cpu_report, format_mjx_report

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
        "--cpu-nstep", type=int, default=10000,
        help="CPU benchmark: steps per rollout (default: 10000)",
    )
    parser.add_argument(
        "--cpu-nthread", type=int, default=1,
        help="CPU benchmark: parallel threads (default: 1)",
    )
    parser.add_argument(
        "--mjx-nstep", type=int, default=1000,
        help="MJX benchmark: steps per rollout (default: 1000)",
    )
    parser.add_argument(
        "--mjx-batch-size", type=int, default=1024,
        help="MJX benchmark: parallel rollouts (default: 1024)",
    )
    parser.add_argument(
        "--mjx-solver", type=str, default="cg", choices=["cg", "newton"],
        help="MJX benchmark: constraint solver (default: cg)",
    )
    args = parser.parse_args()

    # CPU benchmark
    print("=" * 60)
    print("CPU BENCHMARK (Native C Engine)")
    print("=" * 60)

    cpu_bench = CPUBenchmark(
        model_path=args.model,
        nstep=args.cpu_nstep,
        nthread=args.cpu_nthread,
    )
    cpu_result = cpu_bench.run()
    print(format_cpu_report(cpu_result))

    # MJX benchmark
    print("\n" + "=" * 60)
    print("MJX BENCHMARK (GPU-Accelerated)")
    print("=" * 60)

    try:
        from src.benchmarks.mjx_benchmark import MJXBenchmark

        mjx_bench = MJXBenchmark(
            model_path=args.model,
            nstep=args.mjx_nstep,
            batch_size=args.mjx_batch_size,
            solver=args.mjx_solver,
        )
        mjx_result = mjx_bench.run()
        print(format_mjx_report(mjx_result))

        # Comparison
        cpu_steps_per_sec = args.cpu_nstep / cpu_result.sim_times[0]
        mjx_steps_per_sec = mjx_result.total_steps / mjx_result.run_time

        print("\n" + "=" * 60)
        print("COMPARISON")
        print("=" * 60)
        print(f"\n CPU steps/sec  : {cpu_steps_per_sec:,.0f}")
        print(f" MJX steps/sec  : {mjx_steps_per_sec:,.0f}")
        print(f" MJX speedup    : {mjx_steps_per_sec / cpu_steps_per_sec:.1f}x")

    except ImportError as e:
        print(f"\nMJX benchmark skipped: {e}")
        print("Install GPU dependencies: pip install -r requirements-gpu.txt")


if __name__ == "__main__":
    main()
