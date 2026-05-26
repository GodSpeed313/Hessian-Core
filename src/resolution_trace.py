"""Resolution trace scaffolding for the Continuum stack.

This module defines the `ResolutionTrace` data container and the
`TraceFormatter` which emits hashed signatures vs. full semantic traces and
supports audit-time expansion.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, Optional


class TraceType(str, Enum):
    HASHED = "HASHED"
    SEMANTIC = "SEMANTIC"
    PRE_MORTEM = "PRE_MORTEM"


@dataclass
class ResolutionTrace:
    """Core trace container with Gate Condition compliance.

    Fields chosen to satisfy §5 (Gate Condition), §4 (audit expansion seams),
    and §8 (Contract Horizon anchoring).
    """

    # Temporal anchoring
    timestamp: datetime
    valid_for: Optional[timedelta] = None

    # Identity
    domain: str = "unknown"
    entity: str = "unknown"
    triggered_by: str = "unknown"

    # Content and severity
    trace_type: TraceType = TraceType.SEMANTIC
    map_match: Optional[str] = None
    human_readable: Optional[str] = None

    # Audit expansion hooks
    signature_hash: Optional[str] = None
    expansion_key: Optional[str] = None

    # Arbitrary technical payload (SNR, MSE, etc.)
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation of the trace."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "valid_for": (
                int(self.valid_for.total_seconds()) if self.valid_for else None
            ),
            "domain": self.domain,
            "entity": self.entity,
            "triggered_by": self.triggered_by,
            "trace_type": self.trace_type.value,
            "map_match": self.map_match,
            "human_readable": self.human_readable,
            "signature_hash": self.signature_hash,
            "expansion_key": self.expansion_key,
            "payload": self.payload,
        }

    def to_json(self, pretty: bool = True) -> str:
        if pretty:
            return json.dumps(self.to_dict(), indent=2, sort_keys=True)
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


class TraceFormatter:
    """Emits traces and manages hashed vs. semantic outputs.

    Simple in-memory store is used here for scaffolding. In production the
    hashed store would be an append-only, immutable datastore and `expansion_key`
    would be a secure handle to a sealed key-management system.
    """

    def __init__(self) -> None:
        # signature_hash -> full semantic trace JSON
        self._store: Dict[str, str] = {}

    @staticmethod
    def _compute_hash(text: str) -> str:
        h = hashlib.sha256()
        h.update(text.encode("utf-8"))
        return h.hexdigest()

    def emit(self, trace: ResolutionTrace) -> str:
        """Emit a trace.

        - If `trace.trace_type == HASHED` returns a signature hash (and stores
          the full semantic trace for audit-time expansion).
        - If `SEMANTIC` or `PRE_MORTEM` returns the full semantic JSON text.
        """
        semantic = trace.to_json(pretty=False)
        if trace.trace_type == TraceType.HASHED:
            sig = self._compute_hash(semantic)
            # Persist full semantic trace under the signature for audits.
            self._store[sig] = semantic
            trace.signature_hash = sig
            # expansion_key would be set if using an external KMS/encryption.
            trace.expansion_key = None
            return sig

        # For SEMANTIC and PRE_MORTEM return full JSON text directly.
        return semantic

    def expand(self, signature_hash: str) -> Optional[ResolutionTrace]:
        """Audit-time expansion of a hashed signature into a ResolutionTrace.

        Returns `None` if the signature is unknown.
        """
        semantic = self._store.get(signature_hash)
        if semantic is None:
            return None
        data = json.loads(semantic)
        ts = datetime.fromisoformat(data["timestamp"]) if data.get("timestamp") else datetime.utcnow()
        valid_for = timedelta(seconds=data["valid_for"]) if data.get("valid_for") else None
        trace = ResolutionTrace(
            timestamp=ts,
            valid_for=valid_for,
            domain=data.get("domain", "unknown"),
            entity=data.get("entity", "unknown"),
            triggered_by=data.get("triggered_by", "unknown"),
            trace_type=TraceType(data.get("trace_type", TraceType.SEMANTIC.value)),
            map_match=data.get("map_match"),
            human_readable=data.get("human_readable"),
            signature_hash=signature_hash,
            expansion_key=data.get("expansion_key"),
            payload=data.get("payload", {}),
        )
        return trace


__all__ = ["TraceType", "ResolutionTrace", "TraceFormatter"]
