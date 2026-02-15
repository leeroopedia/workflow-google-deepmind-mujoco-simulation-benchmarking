#!/usr/bin/env python3
"""Run CPU-based MuJoCo simulation benchmark.

Measures simulation throughput of the native MuJoCo C engine using
single or multi-threaded rollouts with pseudo-random control noise.

Usage:
    python scripts/run_cpu_benchmark.py model.xml
    python scripts/run_cpu_benchmark.py model.xml --nstep 5000 --nthread 4
    python scripts/run_cpu_benchmark.py --help

Examples:
    # Basic benchmark with defaults (10000 steps, 1 thread)
    python scripts/run_cpu_benchmark.py path/to/humanoid.xml

    # Multi-threaded benchmark
    python scripts/run_cpu_benchmark.py path/to/humanoid.xml --nstep 5000 --nthread 4

    # With custom noise parameters
    python scripts/run_cpu_benchmark.py path/to/model.xml --ctrl-noise-std 0.05 --ctrl-noise-rate 0.2
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmarks.cpu_benchmark import CPUBenchmark
from src.utils.reporting import format_cpu_report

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
        "--nstep", type=int, default=10000,
        help="Number of simulation steps per rollout (default: 10000)",
    )
    parser.add_argument(
        "--nthread", type=int, default=1,
        help="Number of parallel rollout threads (default: 1)",
    )
    parser.add_argument(
        "--npoolthread", type=int, default=0,
        help="Engine-internal thread pool size, 0=disabled (default: 0)",
    )
    parser.add_argument(
        "--ctrl-noise-std", type=float, default=0.01,
        help="Control noise amplitude [0, 1] (default: 0.01)",
    )
    parser.add_argument(
        "--ctrl-noise-rate", type=float, default=0.1,
        help="Noise convergence rate [0, 1] (default: 0.1)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (overrides defaults, CLI overrides config)",
    )
    args = parser.parse_args()

    # Load config if provided
    nstep = args.nstep
    nthread = args.nthread
    npoolthread = args.npoolthread
    ctrl_noise_std = args.ctrl_noise_std
    ctrl_noise_rate = args.ctrl_noise_rate

    if args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        cpu_cfg = config.get("cpu", {})
        nstep = cpu_cfg.get("nstep", nstep)
        nthread = cpu_cfg.get("nthread", nthread)
        npoolthread = cpu_cfg.get("npoolthread", npoolthread)
        ctrl_noise_std = cpu_cfg.get("ctrl_noise_std", ctrl_noise_std)
        ctrl_noise_rate = cpu_cfg.get("ctrl_noise_rate", ctrl_noise_rate)

    benchmark = CPUBenchmark(
        model_path=args.model,
        nstep=nstep,
        nthread=nthread,
        npoolthread=npoolthread,
        ctrl_noise_std=ctrl_noise_std,
        ctrl_noise_rate=ctrl_noise_rate,
    )

    result = benchmark.run()
    print(format_cpu_report(result))


if __name__ == "__main__":
    main()
