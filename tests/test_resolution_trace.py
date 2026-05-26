from datetime import datetime, timedelta

from src.resolution_trace import (
    ResolutionTrace,
    TraceFormatter,
    TraceType,
)


def test_hashed_and_expand():
    fmt = TraceFormatter()
    trace = ResolutionTrace(
        timestamp=datetime.utcnow(),
        valid_for=timedelta(minutes=15),
        domain="Continuum",
        entity="latency_monitor",
        triggered_by="constraint_latency",
        trace_type=TraceType.HASHED,
        map_match="unstable",
        human_readable="Latency exceeded threshold; escalation queued.",
        payload={"snr": 18.2, "mse": 0.003},
    )

    sig = fmt.emit(trace)
    assert isinstance(sig, str) and len(sig) == 64

    expanded = fmt.expand(sig)
    assert expanded is not None
    assert expanded.signature_hash == sig
    assert expanded.domain == "Continuum"


def test_semantic_emit():
    fmt = TraceFormatter()
    trace = ResolutionTrace(
        timestamp=datetime.utcnow(),
        valid_for=None,
        domain="Continuum",
        entity="snr_monitor",
        triggered_by="monitor_reading",
        trace_type=TraceType.SEMANTIC,
        map_match="nominal",
        human_readable="SNR nominal; system operating normally.",
        payload={"snr": 24.5},
    )

    out = fmt.emit(trace)
    assert isinstance(out, str)
    assert '"domain":"Continuum"' in out or '"domain": "Continuum"' in out
