# Demo results (live), Instrument Registry run registry-fticr-metab-1793797577

Spectra are synthetic (instrument/spectra.py). Every number below is read from the run summary JSONs in this folder.

Instrument: 15 T FTICR mass spectrometer (Lab A), tap: Transient capture unit, gate: decider

| Measure | Run 1 (before) | Run 2 (after) |
|---|---|---|
| Edge model | clf-1793797598-e77d076c | clf-1793797713-de4882a2 |
| Gate engine | decider | decider |
| Source | DAQIRI UDP RX | DAQIRI UDP RX |
| Escalation rate | 25% | 0% |
| Windows local / escalated | 30 / 10 | 40 / 0 |
| Known classes 0-3, edge accuracy | 30 of 30 | 30 of 30 |
| Novel compound (class 4) | 10 escalated, 0 correct at edge, of 10 | 0 escalated, 10 correct at edge, of 10 |
| Gate latency p50 / p95 | 111.71 / 113.58 ms | 122.548 / 125.819 ms |
| DAQIRI datagrams received / expected | 1280 / 1280, 0 dropped | 1280 / 1280, 0 dropped |

| Outer loop | Value |
|---|---|
| Cycle | c1793797577-demo |
| Verdict accuracy vs ground truth | 10 of 10 correct (novel recall 1.0, precision 1.0) |
| Reasoner source | bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0 |
| Retrain | 1.734 s on cuda |
| Held-out test accuracy | 1.0 |
