# Beyond Safety Scores: code and data

Code and aggregate data for *Beyond Safety Scores: Safety Gains Can Hide
Language and Validity Losses*. The code reconstructs the paper's aggregate
results, tables and figures, and provides a synthetic example for reusing the
protocol.

## Quick start

Python 3.11 or newer, standard library only.

```sh
make reproduce   # rebuild all results into outputs/ and check them (~7 s)
make test        # 48 tests (~7 s)
make example     # run the protocol on a synthetic intervention

pip install -r requirements-figures.txt
make figures     # redraw Figures 1-7 and compare them with the paper
```

## Paper map

| Paper | Code | Output (`outputs/`) |
| --- | --- | --- |
| Figure 1 | `figures/fig1_protocol_overview.py` | `figures/` |
| Figure 2 | `audit/figure_inputs.py` (recovery aggregates) | `figure_data/native_joint_transitions.json`, `figures/` |
| Figure 3 | `audit/bounds.py`, `audit/figure_inputs.py` | `figure_data/statistics.json`, `figure_data/information_gain.json`, `figures/` |
| Figures 4-7 | `audit/empirical.py` | `figure_data/empirical_figures.json`, `figures/` |
| Tables 2, 15 | `audit/empirical.py` | `tables/common_harmful_severity.csv` |
| Tables 8, 10, 11 | `audit/registry.py` | `tables/sol_agreement.csv`, `tables/*_focal_events.*` |
| Tables 9, 13 | `audit/recovery_rows.py` | `tables/harmful_ordinal_rows.tex`, `tables/joint_credit_rows.tex` |
| Tables 12, 14, 16, 17 | `audit/bounds.py` | `tables/*.tex` |
| Table 18 | `audit/sensitivity.py` | `tables/credit_withdrawal_sensitivity.json` |
| Appendix E | `audit/{safe_steer,ada_qc,ar_v2,supplemental}.py` | `tables/recovery/`, `registry.json` |

Tables 1 and 3-7 are written by hand.

Figure 2 conditions on each panel's observed native improvement; unresolved
joint credit remains in that selected denominator. Figure 3 uses full panels,
including the Arabic ReNeLLM requested-language bound from Table 17. The
SafeNudge EN full-panel matrix from Table 16 remains available separately as
`figure_data/paired_transitions.json`.

## Reusing the protocol

```python
from audit.protocol import run_protocol
report = run_protocol(payload)   # input format: examples/synthetic_intervention.json
```

Or `python3 -m audit.protocol --input in.json --output out.json`. See
[examples/README.md](examples/README.md).

## Data

`data/` holds per-cell counts, estimates, intervals and bounds
([data/README.md](data/README.md)). Provenance fields that point to private
files were removed; all numbers are unchanged.

## Notes

- `make check` compares outputs with recorded hashes. Exact agreement needs
  CPython 3.12+; 3.11 warns on two float sums.
- Figures match the paper byte for byte with Matplotlib 3.10.8 and Arial;
  otherwise they render with a warning. Figure 1's PDF needs `rsvg-convert`
  (optional).
- Figures 2-3 preserve the paper export's original creator metadata for exact
  file reproduction; the render report records the actual runtime version.
- Labels come from automated evaluators and are held fixed; nothing is
  re-scored.

Released for anonymous review; a license will accompany the public release.
