# Vibration Trend Classification and Onset Estimation

A deterministic Python 3.13 (standard-library-only) solution for classifying irregularly sampled vibration time series and estimating baseline change onset times.

## Overview

`main.py` processes every `*.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes the corresponding `*.out` JSON line to `MAKEFUN_OUTPUT_DIR` (default `/output`) with keys `label` (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) and `onset_time` (float within the input time range for changes, `null` otherwise).

### Method

1. **Floor / Inactive Detection**: Identifies tight low-amplitude inactive clusters in log space using sorted multiplicative gaps and time-interspersion checks in O(n log n).
2. **De-glitching**: Removes isolated single-reading sensor glitches for shape and trend analysis while preserving them for active-reading counts and time-span rules (A, B, and C).
3. **Data Sufficiency (Rules A & B)**: Flags `insufficient_data` when active readings number fewer than 15 or span less than 14 days.
4. **Change & Shape Analysis**: Uses dual-heap O(n log n) running medians and log-space MAD scaling to detect persistent shifts and transient spikes, refines onset to the initial departure midpoint, enforces confirmation gates (6+ pre-onset readings over 10+ days, 7+ post-onset readings over 14+ days), and classifies `spike_recovery`, `sustained_rise`, or `step_stable`.
5. **Tail Departure (Rule C)**: When no change is confirmed, checks for 2 to 5 elevated non-glitch readings exclusively at the end spanning under 7 days from the departure midpoint.

## Usage

```bash
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

## Measured Results

- **Dev Examples**: 8/8 passing against the official checker (`dev-1` through `dev-8`).
- **Determinism**: Byte-identical output across repeated runs.
- **30,000-Reading Benchmark**: ~0.32 s wall time (within the 1.2 s per-case cap).
