"""Monitor and resolver logic for Continuum governance state."""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .governance import Arbiter, Constraint, ExecutionMetrics


@dataclass
class MonitorResolver:
    """Resolve governance traces and compute degradation state."""
    arbiter: Arbiter
    constraints: List[Constraint]
    current_state: str = "normal"
    trace_history: List[Dict[str, Any]] = field(default_factory=list)

    def evaluate(self, metrics: ExecutionMetrics) -> List[Dict[str, Any]]:
        """Evaluate current metrics and append the resulting traces."""
        traces = self.arbiter.resolve(self.constraints, metrics.to_dict())
        self.trace_history.extend(traces)
        self.current_state = self._select_state(traces)
        return traces

    def _select_state(self, traces: List[Dict[str, Any]]) -> str:
        """Choose the current governance state from active trace actions."""
        actions = {trace["action"] for trace in traces}
        if "freeze" in actions or "rollback" in actions:
            return "total_freeze"
        if "escalate" in actions:
            return "conservative_model_switch"
        if "warn" in actions:
            return "new_position_halt"
        if "flag" in actions:
            return "position_reduction"
        return "normal"

    def next_degradation_step(self) -> str:
        """Return the next step in the degradation lattice."""
        lattice = self.arbiter.degradation_lattice
        if self.current_state not in lattice:
            return lattice[0]
        current_index = lattice.index(self.current_state)
        return lattice[min(current_index + 1, len(lattice) - 1)]
