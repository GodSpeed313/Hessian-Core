"""Resolution trace formatting utilities for audit logging."""

# pylint: disable=too-many-arguments,too-many-positional-arguments
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ResolutionTraceFormatter:
    """Format governance traces into structured dictionaries and JSON."""

    def format_trace(
        self,
        domain: str,
        entity: str,
        triggered_by: str,
        map_match: str,
        rationale: str,
        priority: str,
        action: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Create a single resolution trace from governance event values."""
        trace = {
            "timestamp": time.time(),
            "domain": domain,
            "entity": entity,
            "triggered_by": triggered_by,
            "map_match": map_match,
            "rationale": rationale,
            "priority": priority,
            "action": action,
            "data": data,
        }
        return trace

    def to_json(self, trace: Dict[str, Any]) -> str:
        """Serialize a trace dictionary to a canonical JSON string."""
        return json.dumps(trace, indent=2, sort_keys=True)

    def map_signal_quality(self, snr: float) -> str:
        """Map an SNR value to a human-readable signal quality state."""
        if snr >= 20.0:
            return "nominal"
        if 15.0 <= snr < 20.0:
            return "unstable"
        return "critical"

    def schema(self) -> List[str]:
        """Return the expected trace schema fields."""
        return [
            "timestamp",
            "domain",
            "entity",
            "triggered_by",
            "map_match",
            "rationale",
            "priority",
            "action",
            "data",
        ]
