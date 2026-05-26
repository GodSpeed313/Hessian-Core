"""Sandbox runner for the Continuum stack prototype."""

# pylint: disable=C0413
import os
import sys
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.governance import (
    Arbiter,
    Constraint,
    Domain,
    Entity,
    ExecutionMetrics,
    PriorityLevel,
    ViolationAction,
)
from src.monitor import MonitorResolver
from src.mock_feed import MarketSpikeFeed
from src.quantization import AdaptiveGroupQuantizer

# pylint: enable=C0413


def main():
    """Run the sandbox with a synthetic market feed and governance loop."""
    feed = MarketSpikeFeed(batch_size=128, feature_dim=128)
    quantizer = AdaptiveGroupQuantizer(
        qmax=127,
        min_group_size=16,
        max_group_size=128,
        stall_threshold=0.8,
    )
    arbiter = Arbiter(
        name="ContinuumArbiter",
        acceptable_evolution=[
            "weight_adjustment within bounds(minus 15%, plus 15%)",
        ],
        never_acceptable=["constraint_removal", "constraint_inversion"],
        requires_human_review=[
            "new_constraint_introduction",
            "priority_escalation_above(critical)",
        ],
        acceptance_monitor=
        "flag if acceptance_rate > baseline(plus 20%) over 7 days",
    )
    constraints = [
        Constraint(
            entity=Entity(name="latency_monitor", type="float", value=None),
            monitor="latency_ms",
            against=75.0,
            rule="less_than",
            priority=PriorityLevel.HIGH,
            on_violation=ViolationAction.ESCALATE,
            decay_check=5,
            valid_for="1h",
        ),
        Constraint(
            entity=Entity(name="stall_probability", type="float", value=None),
            monitor="stall_probability",
            against=0.5,
            rule="less_than",
            priority=PriorityLevel.MEDIUM,
            on_violation=ViolationAction.WARN,
            decay_check=3,
            valid_for="30m",
        ),
    ]
    monitor = MonitorResolver(arbiter=arbiter, constraints=constraints)

    for idx, (batch, spike) in enumerate(feed.stream(iterations=5)):
        start = time.time()
        result = quantizer.quantize(batch)
        duration_ms = (time.time() - start) * 1000.0

        metrics = ExecutionMetrics(
            domain=Domain(name="Continuum", audit_interval=60).name,
            snr=result.snr,
            mse=result.mse,
            latency_ms=duration_ms,
            balance=1_000_000.0,
            drawdown=0.08 if spike else 0.02,
            stall_probability=result.stall_probability,
        )

        traces = monitor.evaluate(metrics)
        print(
            f"Batch {idx + 1}: spike={spike}, "
            f"group_state={monitor.current_state}",
        )
        print(
            f"  latency={metrics.latency_ms:.2f}ms, "
            f"snr={metrics.snr:.2f}, "
            f"mse={metrics.mse:.6f}, "
            f"stall={metrics.stall_probability:.3f}",
        )
        for trace in traces:
            print("  TRACE:", trace)
        print("---")

    return monitor


if __name__ == "__main__":
    main()
