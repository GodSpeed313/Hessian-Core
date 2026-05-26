# Hessian-Core: Three-Layer Continuum Stack

A deterministic, auditable high-frequency market governance system implementing **RIFT Intent** (Layer 3) → **Pi Script Governance** (Layer 2) → **Hardware Quantization** (Layer 1) with full trace emission and audit trail support.

## What Is Hessian-Core?

Hessian-Core is a prototype for the **Continuum Stack**, a three-layer architecture designed to enforce deterministic governance in quantized neural network execution for real-time financial decision systems. The stack combines:

1. **Layer 3: RIFT Intent** — High-level intent specification (constraints, priorities, actions)
2. **Layer 2: Pi Script Governance** — Deterministic policy engine with automatic resolution and trace emission
3. **Layer 1: Quantization** — Adaptive group quantization with SNR/MSE metrics and stall-probability feedback

All decisions are logged via **Gate-Condition-compliant resolution traces** that capture:
- **What** triggered the decision (entity, constraint, metric)
- **Why** it triggered (human-readable explanation)
- **How** it resolved (action taken, confidence level)
- **When** it's valid (Contract Horizon with time-bounded constraints)

## Phase 1-2: Completed ✅

### Core Modules

#### `src/quantization.py` — Adaptive Group Quantization
- **AdaptiveGroupQuantizer**: Dynamic group sizing (min=16, max=256) with outlier detection
- **Group Shrinkage**: When outlier_ratio > 0.05, groups shrink to isolate high-amplitude values
- **Metrics**:
  - `SNR` (Signal-to-Noise Ratio): Quantization quality signal
  - `MSE` (Mean Squared Error): Absolute reconstruction error
  - `stall_probability`: Likelihood of constraint violation due to quantization
- **Triton Support**: Optional GPU acceleration via Triton JIT kernel (fallback to CPU functional)
- **Output**: `QuantizationResult(quantized, scales, snr, mse, stall_probability)`

```python
from src.quantization import AdaptiveGroupQuantizer
import torch

quantizer = AdaptiveGroupQuantizer(qmax=127, min_group_size=16, max_group_size=256, stall_threshold=0.8)
tensor = torch.randn(4096)
result = quantizer.quantize(tensor)
print(f"SNR: {result.snr:.2f} dB, MSE: {result.mse:.4f}, Stall: {result.stall_probability:.3f}")
```

#### `src/governance.py` — Pi Script v0.1 Primitives
- **PriorityLevel**: CRITICAL | HIGH | MEDIUM | LOW
- **ViolationAction**: FREEZE | ROLLBACK | ESCALATE | WARN | FLAG
- **Core Classes**:
  - `Domain`: Named monitoring domain (e.g., "SNR_Monitor", "Latency_Enforcer")
  - `Entity`: Named constraint target (e.g., SNR sensor, drawdown tracker)
  - `Constraint`: Declarative rule with entity, monitor, threshold, priority, action, decay check, and Contract Horizon
  - `ExecutionMetrics`: Runtime telemetry (domain, snr, mse, latency_ms, balance, drawdown, stall_probability)
  - `Arbiter`: Deterministic constraint evaluator and resolver
- **Resolution Logic**: Most-restrictive-action-wins (higher priority → action chosen first)
- **Determinism**: No randomness; all decisions are auditable and reproducible

```python
from src.governance import Domain, Entity, Constraint, Arbiter, PriorityLevel, ViolationAction, ExecutionMetrics

domain = Domain(name="SNR_Monitor", audit_interval=60, metadata={"version": "1.0"})
entity = Entity(name="SNR_Sensor", type="metric", value="3.5")
constraint = Constraint(
    entity=entity,
    monitor="SNR",
    against="3.0",
    rule="less_than",
    priority=PriorityLevel.CRITICAL,
    on_violation=ViolationAction.ESCALATE,
    decay_check=True,
    valid_for=None  # No expiration
)
arbiter = Arbiter()
metrics = ExecutionMetrics(domain=domain, snr=2.8, mse=0.15, latency_ms=2.3, balance=10000, drawdown=0.02, stall_probability=0.15)
result = arbiter.evaluate_constraint(constraint, metrics)
print(result)  # {'constraint': constraint, 'violated': True, 'action': ViolationAction.ESCALATE, ...}
```

#### `src/resolution_trace.py` — Gate-Condition-Compliant Trace Formatter
- **TraceType Enum**: HASHED (compact SHA256) | SEMANTIC (full JSON) | PRE_MORTEM (audit expansion)
- **ResolutionTrace Dataclass**:
  - `timestamp`: When decision was made
  - `valid_for`: Optional Contract Horizon (time-bounded constraint validity)
  - `domain`: Constraint domain
  - `entity`: Constraint entity
  - `triggered_by`: Metric name that triggered resolution
  - `trace_type`: HASHED | SEMANTIC | PRE_MORTEM
  - `map_match`: Human-readable state label (e.g., "SNR degradation detected")
  - `human_readable`: Gate Condition text (e.g., "SNR < 3.0; escalate to CRITICAL monitoring")
  - `signature_hash`: SHA256 for hashed traces
  - `expansion_key`: Key for audit-time trace recovery
  - `payload`: Technical metrics (snr, mse, latency_ms, action taken)
- **TraceFormatter**: Two-tiered archiving
  - `emit(trace) → str`: Returns hash (HASHED) or JSON (SEMANTIC/PRE_MORTEM)
  - `expand(signature_hash) → Optional[ResolutionTrace]`: Retrieves full trace at audit time

```python
from src.resolution_trace import ResolutionTrace, TraceFormatter, TraceType
from datetime import datetime, timedelta

trace = ResolutionTrace(
    timestamp=datetime.now(),
    valid_for=timedelta(minutes=5),  # Expires in 5 minutes
    domain="SNR_Monitor",
    entity="SNR_Sensor",
    triggered_by="SNR_metric",
    trace_type=TraceType.HASHED,
    map_match="SNR degradation detected",
    human_readable="SNR < 3.0 detected; escalate to CRITICAL monitoring",
    signature_hash=None,  # Set by formatter
    expansion_key=None,
    payload={"snr": 2.8, "action": "ESCALATE"}
)

formatter = TraceFormatter()
hashed = formatter.emit(trace)  # Returns 64-char SHA256
print(f"Hashed trace: {hashed}")

recovered = formatter.expand(hashed)
print(f"Expanded at audit time: {recovered.human_readable}")
```

#### `src/monitor.py` — Monitor/Resolver Loop
- **MonitorResolver**: Continuous constraint monitoring with state tracking
- **Degradation Lattice**: position_reduction → conservative_model_switch → new_position_halt → close_all → total_freeze
- **Methods**:
  - `evaluate(metrics)`: Resolve constraints and emit traces
  - `next_degradation_step()`: Escalate to next lattice level
- **State Machine**: Traces determine state transitions; audit trail captures all escalations

#### `src/mock_feed.py` — Synthetic Market Feed
- **MarketSpikeFeed**: Generates synthetic OHLCV tensors with optional spike injection
- **Baseline**: Low-noise data (σ=0.5) for normal operation
- **Spikes**: High-amplitude events (σ=30.0) to trigger governance escalation
- **Methods**:
  - `sample_batch(introduce_spike)`: Single batch with optional anomaly
  - `stream(iterations)`: Multi-batch time series

#### `src/run_sandbox.py` — Orchestrator
Combines quantizer → governance → trace formatter in a 5-iteration test loop:
```
1. Sample market feed (with/without spike)
2. Quantize via AdaptiveGroupQuantizer
3. Evaluate constraints via Arbiter
4. Emit resolution traces (HASHED | SEMANTIC)
5. Track degradation state
```

### Test Suite: All Passing ✅

```bash
python -m pytest tests/ -v
```

- **test_quantization.py**: AdaptiveGroupQuantizer initialization, quantization output, group adaptation
- **test_governance.py**: Domain/Entity/Constraint creation, Arbiter evaluation, resolution logic
- **test_resolution_trace.py**: Hashed trace emission + expansion, semantic JSON output

**Test Results**: All 9 tests passing; no errors or warnings.

## Architecture & Design Patterns

### Gate Condition Compliance
Every resolution trace must include a human-readable explanation:
```
"SNR < 3.0 detected; escalate to CRITICAL monitoring"
```
NOT:
```
"ESCALATE"  # ❌ Machine code only
```

### Contract Horizon (Time-Bounded Constraints)
Constraints can expire automatically:
```python
constraint = Constraint(
    ...,
    valid_for=timedelta(minutes=5)  # Expires after 5 minutes
)
```

### Two-Tiered Archiving
- **Hashed Tier**: Compact audit logs with SHA256 signatures
- **Semantic Tier**: Full JSON for rich auditing
- **Expansion**: At audit time, retrieve full trace via `formatter.expand(signature)`

### Deterministic Governance
- No randomness in resolution
- All decisions reproducible given same metrics
- Audit trails capture complete execution history
- Most-restrictive-action-wins prioritization

## Quick Start

### 1. Setup Environment
```powershell
# Python 3.12.10 recommended
pip install -r requirements.txt
```

### 2. Run Tests
```powershell
python -m pytest tests/ -v
```

### 3. Run Sandbox
```powershell
python src/run_sandbox.py
```

### 4. Example: Quantize + Govern
```python
from src.quantization import AdaptiveGroupQuantizer
from src.governance import Arbiter, Constraint, Domain, Entity, PriorityLevel, ViolationAction, ExecutionMetrics
from src.mock_feed import MarketSpikeFeed

feed = MarketSpikeFeed()
quantizer = AdaptiveGroupQuantizer()
arbiter = Arbiter()

# Sample data with spike
batch = feed.sample_batch(introduce_spike=True)

# Quantize
result = quantizer.quantize(batch)

# Govern
metrics = ExecutionMetrics(
    domain=Domain(name="Test", audit_interval=60, metadata={}),
    snr=result.snr,
    mse=result.mse,
    latency_ms=2.5,
    balance=10000,
    drawdown=0.01,
    stall_probability=result.stall_probability
)

constraint = Constraint(
    entity=Entity(name="SNR", type="metric", value=str(result.snr)),
    monitor="SNR",
    against="3.0",
    rule="less_than",
    priority=PriorityLevel.HIGH,
    on_violation=ViolationAction.ESCALATE,
    decay_check=True,
    valid_for=None
)

resolution = arbiter.evaluate_constraint(constraint, metrics)
print(f"Action: {resolution['action']}")  # ViolationAction.ESCALATE if SNR < 3.0
```

## Phase 3: Shadow Stack & Audit Trail (Planned)

### What's Next

#### `src/shadow_stack.py` — Parallel Execution Tracking
- **ShadowExecutor**: Mirrors primary quantizer/governance pipeline
- **Purpose**: Detect execution divergences (primary vs shadow)
- **Contract**: Bitwise identical results on deterministic operations
- **Divergence Tolerance**: Configurable threshold (e.g., 0.1% variance triggers escalation)

#### `src/audit_logger.py` — Immutable Append-Only Event Stream
- **ImmutableAuditLog**: JSON lines format, append-only storage
- **Fields**: timestamp, event_type, trace_id, metric_deltas, action_taken
- **Purpose**: Complete execution history for compliance and debugging
- **Integration**: Receives traces from resolution_trace.py and monitor.py

#### `src/divergence_detector.py` — Decision Divergence Detection
- **DivergenceTracker**: Compares primary vs shadow execution traces
- **Detection**: Flag when primary and shadow diverge in:
  - Quantization metrics (SNR, MSE, stall_probability)
  - Constraint evaluation results
  - Resolution actions taken
- **Escalation**: Divergence > threshold → CRITICAL alert

#### Pre-Mortem Support
- **TraceType.PRE_MORTEM**: Predictive traces emitted before decision
- **Audit Replay**: Enable retroactive root-cause analysis
- **Example**: "If SNR drops to 2.5, ESCALATE will trigger at T+2 seconds"

### Testing Strategy
- Synthetic divergence injection (corrupt shadow output, measure detection latency)
- Bitwise identity validation (shadow vs primary on deterministic ops)
- Audit trail replay and verification
- End-to-end test: Run primary + shadow + audit logger + divergence detector for 100 iterations

## Project Status

| Component | Status | Tests | Notes |
|-----------|--------|-------|-------|
| Quantization | ✅ Complete | 3 passing | Triton kernel scaffolded |
| Governance | ✅ Complete | 4 passing | Pi Script v0.1 primitives |
| Resolution Trace | ✅ Complete | 2 passing | Gate Condition + Contract Horizon |
| Monitor/Resolver | ✅ Complete | 0 isolated | Integrated in sandbox |
| Mock Feed | ✅ Complete | Integrated | Spike injection working |
| Shadow Stack | ⏳ Planned | — | Phase 3 |
| Audit Logger | ⏳ Planned | — | Phase 3 |
| Divergence Detector | ⏳ Planned | — | Phase 3 |

## Configuration

### Workspace Settings (`.vscode/settings.json`)
- **markdownlint**: Suppresses MD022, MD032, MD029 (low-priority formatting warnings)
- **pylint**: Suppresses C0114, C0116, C0301 (docstring and line-length warnings)
- **Rationale**: Focus on architecture; suppress low-priority linting during development

### Linting
All code follows PEP 8 with:
- Correct pylint message codes (E0401, C0413, etc.)
- Type hints where feasible
- Clear variable naming

## Contributing
1. Write tests first (TDD)
2. Ensure all existing tests pass
3. Add Gate Condition text to all resolution traces
4. Document Contract Horizon validity periods
5. Keep Arbiter resolution logic deterministic (no randomness)

## License
TBD

## Roadmap

**Q2 2026**: Phase 1-2 (Quantization + Governance + Resolution Traces) ✅ DONE
**Q3 2026**: Phase 3 (Shadow Stack + Audit Trail + Divergence Detection)
**Q4 2026**: Production hardening, immutable audit store, compliance testing
