# MuJoCo Simulation Benchmarking

> Measure and compare MuJoCo physics simulation performance across CPU (single/multi-threaded) and GPU (MJX) backends.

## Overview

### What is this?

A benchmarking toolkit for [MuJoCo](https://github.com/google-deepmind/mujoco) that measures how fast your physics simulations run. It tests the native C engine on CPU and the JAX-accelerated MJX backend on GPU, reporting steps per second, realtime factors, solver statistics, and profiler breakdowns.

### Why use this?

When building robotics simulations or reinforcement learning environments, simulation speed is often the bottleneck. This workflow helps you:

- **Quantify throughput** for a specific model before committing to a hardware setup
- **Compare backends** to decide between CPU and GPU execution
- **Identify bottlenecks** via solver iteration counts, contact statistics, and internal profiler data
- **Validate optimizations** by measuring before/after performance with reproducible benchmarks

### When to use this?

Use this when you need to evaluate simulation speed for a new model, compare performance across CPU core counts or GPU types, profile which simulation phases (collision, constraint solving, integration) dominate runtime, or verify that engine or model changes improve performance.

**Example use cases:**
- Benchmarking a humanoid model to determine if GPU acceleration is worthwhile for your RL training loop
- Comparing single-threaded vs. multi-threaded CPU performance for a manipulation task
- Profiling a complex scene to find whether collision detection or constraint solving is the bottleneck

---

## Quick Start

### Prerequisites

- Python 3.10+
- MuJoCo 3.0+ (`pip install mujoco`)
- For GPU benchmarks: CUDA-capable GPU with JAX GPU support

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-deepmind-mujoco-simulation-benchmarking.git
cd workflow-google-deepmind-mujoco-simulation-benchmarking
pip install -r requirements.txt
```

For GPU (MJX) benchmarking, also install:

```bash
pip install -r requirements-gpu.txt
```

### Basic Usage

```bash
# CPU benchmark with a MuJoCo model
python scripts/run_cpu_benchmark.py path/to/model.xml

# GPU (MJX) benchmark
python scripts/run_mjx_benchmark.py path/to/model.xml

# Compare CPU vs GPU side-by-side
python scripts/compare_backends.py path/to/model.xml
```

MuJoCo ships with built-in models. You can benchmark any `.xml` model file:

```bash
# Find MuJoCo's built-in models
python -c "import mujoco; print(mujoco.__path__[0])"
# Then use a model from that directory, e.g.:
python scripts/run_cpu_benchmark.py /path/to/mujoco/model/humanoid/humanoid.xml
```

---

## Project Structure

```
workflow-google-deepmind-mujoco-simulation-benchmarking/
├── README.md
├── requirements.txt              # Core dependencies (CPU)
├── requirements-gpu.txt          # GPU/MJX dependencies
├── config/
│   └── default.yaml              # Default benchmark parameters
├── src/
│   ├── __init__.py
│   ├── benchmarks/
│   │   ├── __init__.py
│   │   ├── cpu_benchmark.py      # Native C engine benchmark
│   │   └── mjx_benchmark.py      # MJX GPU-accelerated benchmark
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py             # Model loading and keyframe setup
│   └── utils/
│       ├── __init__.py
│       ├── noise.py              # Ornstein-Uhlenbeck control noise
│       └── reporting.py          # Performance metric formatting
├── scripts/
│   ├── run_cpu_benchmark.py      # CPU benchmark entry point
│   ├── run_mjx_benchmark.py      # MJX benchmark entry point
│   └── compare_backends.py       # Side-by-side comparison
├── tests/
│   ├── __init__.py
│   ├── test_noise.py
│   └── test_reporting.py
└── .gitignore
```

**Why this structure?** This is an evaluation/benchmarking workflow with two distinct compute backends (CPU and GPU). The code is organized by responsibility: `benchmarks/` contains the core measurement logic for each backend, `models/` handles loading, `utils/` provides shared infrastructure (noise generation, reporting), and `scripts/` exposes clear CLI entry points. This separation makes it straightforward to add new backends or modify reporting without touching benchmark logic.

---

## Configuration

Benchmark parameters can be set via CLI flags, a YAML config file, or both (CLI takes precedence).

```bash
# Using a config file
python scripts/run_cpu_benchmark.py model.xml --config config/default.yaml

# CLI flags override config values
python scripts/run_cpu_benchmark.py model.xml --config config/default.yaml --nstep 5000
```

### Key Parameters

#### CPU Benchmark

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `nstep` | `--nstep` | `10000` | Simulation steps per rollout |
| `nthread` | `--nthread` | `1` | Parallel rollout threads |
| `npoolthread` | `--npoolthread` | `0` | Engine-internal thread pool (0=disabled) |
| `ctrl_noise_std` | `--ctrl-noise-std` | `0.01` | Control noise amplitude [0, 1] |
| `ctrl_noise_rate` | `--ctrl-noise-rate` | `0.1` | Noise convergence rate [0, 1] |

#### MJX (GPU) Benchmark

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `nstep` | `--nstep` | `1000` | Simulation steps per rollout |
| `batch_size` | `--batch-size` | `1024` | Parallel rollouts on GPU |
| `unroll_steps` | `--unroll-steps` | `1` | XLA loop unroll length |
| `solver` | `--solver` | `cg` | Constraint solver (`cg` or `newton`) |
| `iterations` | `--iterations` | `1` | Solver iterations per step |
| `ls_iterations` | `--ls-iterations` | `4` | Linesearch iterations |

---

## Detailed Usage

### Step-by-Step Guide

The benchmarking workflow follows five steps:

1. **Load model and configure** - Parse the model file and benchmark parameters. If the model contains a keyframe named "test", it is used as the initial state.

2. **Allocate resources** - Create per-thread `MjData` instances (CPU) or batched device arrays (MJX). Each thread/batch gets independent simulation state.

3. **Generate control sequence** - Pre-compute deterministic control signals using an Ornstein-Uhlenbeck process with Halton quasi-random sequences. This ensures reproducible benchmarks that exercise contact dynamics.

4. **Execute rollouts** - Run the simulation for the specified number of steps, accumulating performance statistics (contacts, constraints, solver iterations).

5. **Report metrics** - Compute and display throughput (steps/sec), realtime factor, average solver iterations, and memory usage.

### CPU Multi-Threaded Benchmarking

```bash
# 4 independent parallel rollouts
python scripts/run_cpu_benchmark.py model.xml --nthread 4

# With engine-internal thread pool (parallelizes constraint solving)
python scripts/run_cpu_benchmark.py model.xml --npoolthread 8
```

### MJX Solver Comparison

```bash
# CG solver (default, faster per-iteration)
python scripts/run_mjx_benchmark.py model.xml --solver cg --iterations 4

# Newton solver (fewer iterations needed)
python scripts/run_mjx_benchmark.py model.xml --solver newton --iterations 1
```

### Control Noise Parameters

The control noise uses an Ornstein-Uhlenbeck process to generate smooth, correlated actuator inputs:

- `ctrl_noise_std` controls the amplitude of the noise
- `ctrl_noise_rate` controls how quickly the signal reverts to the midpoint (higher = faster reversion)

```bash
# More aggressive noise for stress testing
python scripts/run_cpu_benchmark.py model.xml --ctrl-noise-std 0.1 --ctrl-noise-rate 0.05
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all public function signatures.

---

## References

- [MuJoCo GitHub Repository](https://github.com/google-deepmind/mujoco) - Source implementation (`sample/testspeed.cc`, `mjx/mujoco/mjx/testspeed.py`)
- [MuJoCo Documentation](https://mujoco.readthedocs.io) - Official docs
- [MJX Documentation](https://mujoco.readthedocs.io/en/stable/mjx.html) - GPU-accelerated backend

---

## License

This project is licensed under the Apache License 2.0 - see the [MuJoCo License](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) for the original source.
