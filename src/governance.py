"""Governance primitives and arbiter resolution for the Continuum stack."""

# pylint: disable=too-many-instance-attributes
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from .traces import ResolutionTraceFormatter


class PriorityLevel(str, Enum):
    """Governance priority levels for constraint violations."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ViolationAction(str, Enum):
    """Action types that can result from a governance violation."""

    FREEZE = "freeze"
    ROLLBACK = "rollback"
    ESCALATE = "escalate"
    WARN = "warn"
    FLAG = "flag"


@dataclass
class Domain:
    """Declarative domain context for Pi Script governance."""

    name: str
    audit_interval: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Entity:
    """Governance entity representation for monitoring and constraints."""

    name: str
    type: str
    value: Any


@dataclass
class Constraint:
    """Declarative constraint structure for Pi Script enforcement."""

    entity: Entity
    monitor: str
    against: Any
    rule: str
    priority: PriorityLevel
    on_violation: ViolationAction
    decay_check: int
    valid_for: str
    last_checked: Optional[float] = None


@dataclass
class MapRule:
    """Mapping rule from machine states to human-readable terms."""

    target: str
    maps_to: str
    triggers: List[str]


@dataclass
class Enforce:
    """Enforcement block pairing entities with constraints."""

    entity: Entity
    constraints: List[Constraint]


@dataclass
class Arbiter:  # pylint: disable=too-many-instance-attributes
    """Meta-governance arbiter that resolves constraints to actions."""

    name: str
    acceptable_evolution: List[str]
    never_acceptable: List[str]
    requires_human_review: List[str]
    acceptance_monitor: str
    trace_formatter: ResolutionTraceFormatter = field(
        default_factory=ResolutionTraceFormatter,
    )
    degradation_lattice: List[str] = field(
        default_factory=lambda: [
            "position_reduction",
            "conservative_model_switch",
            "new_position_halt",
            "close_all",
            "total_freeze",
        ],
    )

    def evaluate_constraint(
        self,
        constraint: Constraint,
        metrics: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Evaluate a single constraint against current execution metrics."""
        value = metrics.get(constraint.monitor)
        if value is None:
            return self.trace_formatter.format_trace(
                domain=metrics.get("domain", "unknown"),
                entity=constraint.entity.name,
                triggered_by=constraint.monitor,
                map_match="monitor_error",
                rationale="Monitor returned null or missing value",
                priority=constraint.priority.value,
                action=ViolationAction.FLAG.value,
                data=metrics,
            )

        if constraint.rule == "less_than":
            is_violation = value >= constraint.against
        elif constraint.rule == "greater_than":
            is_violation = value <= constraint.against
        elif constraint.rule == "range":
            low, high = constraint.against
            is_violation = low > value or value > high
        else:
            is_violation = False

        if is_violation:
            return self.trace_formatter.format_trace(
                domain=metrics.get("domain", "unknown"),
                entity=constraint.entity.name,
                triggered_by=constraint.monitor,
                map_match=constraint.rule,
                rationale=(
                    f"Value {value} violated {constraint.rule} against "
                    f"{constraint.against}"
                ),
                priority=constraint.priority.value,
                action=constraint.on_violation.value,
                data=metrics,
            )
        return None

    def resolve(
        self,
        constraints: List[Constraint],
        metrics: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Resolve active constraints and return a list of decision traces."""
        traces: List[Dict[str, Any]] = []
        actions: List[str] = []
        for constraint in constraints:
            trace = self.evaluate_constraint(constraint, metrics)
            if trace:
                traces.append(trace)
                actions.append(trace["action"])

        if "freeze" in actions or "rollback" in actions:
            trace = self.trace_formatter.format_trace(
                domain=metrics.get("domain", "unknown"),
                entity="arbiter",
                triggered_by="action_resolution",
                map_match="most_restrictive_rule",
                rationale="Applied most restrictive action from active violations",
                priority=PriorityLevel.CRITICAL.value,
                action=ViolationAction.FREEZE.value,
                data={"resolved_actions": actions},
            )
            traces.append(trace)
        return traces


@dataclass
class ExecutionMetrics:
    """Execution metrics packaged for governance evaluation."""

    domain: str
    snr: float
    mse: float
    latency_ms: float
    balance: float
    drawdown: float
    stall_probability: float

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable representation of current metrics."""
        return {
            "domain": self.domain,
            "snr": self.snr,
            "mse": self.mse,
            "latency_ms": self.latency_ms,
            "balance": self.balance,
            "drawdown": self.drawdown,
            "stall_probability": self.stall_probability,
        }
