"""Tests for benchmark reporting."""

from src.utils.reporting import (
    CPUBenchmarkResult,
    MJXBenchmarkResult,
    format_cpu_report,
    format_mjx_report,
)


def test_cpu_report_single_thread():
    """Single-thread CPU report should contain expected fields."""
    result = CPUBenchmarkResult(
        nstep=1000,
        nthread=1,
        npoolthread=0,
        timestep=0.002,
        nv=27,
        sim_times=[0.5],
        contacts=[5000],
        constraints=[10000],
        solver_iterations=[3000.0],
        solver_name="Newton",
        arena_usage_frac=0.15,
        arena_bytes=1048576,
    )
    report = format_cpu_report(result)
    assert "Steps per second" in report
    assert "Realtime factor" in report
    assert "Newton" in report
    assert "27" in report  # degrees of freedom


def test_cpu_report_multi_thread():
    """Multi-thread CPU report should include summary."""
    result = CPUBenchmarkResult(
        nstep=1000,
        nthread=4,
        npoolthread=0,
        timestep=0.002,
        nv=27,
        sim_times=[0.5, 0.6, 0.55, 0.52],
        contacts=[5000, 5100, 5050, 5020],
        constraints=[10000, 10200, 10100, 10050],
        solver_iterations=[3000.0, 3100.0, 3050.0, 3020.0],
        solver_name="CG",
        arena_usage_frac=0.10,
        arena_bytes=2097152,
    )
    report = format_cpu_report(result)
    assert "Summary for all 4 threads" in report
    assert "Details for thread 0" in report


def test_mjx_report():
    """MJX report should contain expected fields."""
    result = MJXBenchmarkResult(
        nstep=1000,
        batch_size=1024,
        timestep=0.002,
        jit_time=12.5,
        run_time=2.3,
        total_steps=1024000,
    )
    report = format_mjx_report(result)
    assert "JIT time" in report
    assert "1024 parallel rollouts" in report
    assert "steps per second" in report
