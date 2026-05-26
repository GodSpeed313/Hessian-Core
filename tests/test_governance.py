from src.governance import Arbiter, Constraint, Domain, Entity, ExecutionMetrics, PriorityLevel, ViolationAction


def test_arbiter_detects_high_latency_violation():
    domain = Domain(name="Continuum", audit_interval=60)
    entity = Entity(name="latency_monitor", type="float", value=None)
    constraint = Constraint(
        entity=entity,
        monitor="latency_ms",
        against=50.0,
        rule="less_than",
        priority=PriorityLevel.HIGH,
        on_violation=ViolationAction.ESCALATE,
        decay_check=5,
        valid_for="1h",
    )
    arbiter = Arbiter(
        name="ContinuumArbiter",
        acceptable_evolution=["weight_adjustment within bounds(minus 15%, plus 15%)"],
        never_acceptable=["constraint_removal", "constraint_inversion"],
        requires_human_review=["new_constraint_introduction", "priority_escalation_above(critical)"],
        acceptance_monitor="flag if acceptance_rate > baseline(plus 20%) over 7 days",
    )
    metrics = ExecutionMetrics(
        domain=domain.name,
        snr=18.0,
        mse=0.002,
        latency_ms=120.0,
        balance=1_000_000.0,
        drawdown=0.05,
        stall_probability=0.1,
    ).to_dict()
    traces = arbiter.resolve([constraint], metrics)
    assert len(traces) == 1
    assert traces[0]["action"] == ViolationAction.ESCALATE.value
    assert "latency_ms" in traces[0]["triggered_by"]
    print("Governance test passed:", traces[0])
