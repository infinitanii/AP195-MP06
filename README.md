# MP06: Nagel-Schreckenberg Traffic Model

Physics 195 (Complex Systems), AGBAY, Tristan Michael (2024-00281)

1D Nagel-Schreckenberg cellular automaton on a circular road, written in Python (NumPy, Matplotlib).

| File | Contents |
|---|---|
| `ns_traffic.ipynb` | Notebook with all code and outputs (KR1 to KR4) |
| `ns_traffic.py` | Same code as a script; running it recreates all figures |
| `figures/` | Space-time diagram, fundamental diagram, congestion order parameter, two-lane comparison |

Run with `python ns_traffic.py` (takes about 4 minutes).

- KR1: `step_nasch` follows the pseudocode line by line; `step_fast` is a faster version that gives identical roads.
- KR2: density sweep for p = 0 and p = 0.3, checked against the exact p = 0 result J = min(5ρ, 1 − ρ).
- Advanced KR3: fraction of stopped cars and jam cluster sizes near the critical density.
- KR4: two-lane model with the symmetric lane-change rules of Rickert et al., Physica A 231, 534 (1996).
