# Hessian-Core Continuum Stack Prototype

This repository contains the first scaffold for the Continuum stack:

- `src/quantization.py` — Adaptive group quantization prototype with SNR/MSE/stall metrics
- `src/mock_feed.py` — Synthetic high-frequency market feed with spike injection
- `src/governance.py` — Pi Script-style governance primitives and arbiter logic
- `src/traces.py` — Resolution trace formatter with human-readable signal quality mapping
- `tests/` — Validation tests for quantization and governance behavior

## Quick Start
1. Create an isolated Python environment with Python 3.10+.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the repository tests:

```powershell
python -m pytest tests/test_quantization.py tests/test_governance.py
```

4. Run the sandbox prototype:

```powershell
python src/run_sandbox.py
```

## Next Steps
- Add Triton kernels for true hardware-level quantization in `src/quantization.py`
- Extend `src/governance.py` with the Pi Script parser and a monitor/resolver loop
- Build the shadow stack comparator and immutable JSON audit trail
