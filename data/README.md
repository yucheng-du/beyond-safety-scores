# Data

Aggregate study results: per-cell counts, estimates with recorded resampling
intervals, completion bounds, contingency tables and histograms. No prompts,
generations, row-level scores, item or cluster IDs, or weights. `SHA256SUMS`
covers every file and is checked by `reproduce.py`.

Units: *arm record* = one response of one arm (off or on); *pair* = the off/on
responses to one input; *cluster* = an opaque semantic cluster (resampling
unit); *cell* = one method, block, language and metric. Small cells are
reported with their full census, not suppressed.

| File | Contents |
| --- | --- |
| `registry/three_method_aggregate.json` | Main registry: blocks, COMMON metrics, native effects, transport contrasts, judge channels, coverage |
| `registry/safenudge_aggregate.json` | SafeNudge: native and COMMON effects, Luna/Sol agreement, transitions |
| `registry/behavioral_transitions.json` | 22 focal co-occurrence claims with rates, intervals and bounds |
| `registry/paper_tables.json` | Method and axis registries; AdaSteer focal claims (Table 10) |
| `adasteer/transition_aggregate.json` | AdaSteer transitions by block, label family and stratum |
| `adasteer/arm_{zh,ar,bn,sw}.json` | AdaSteer target-language arm diagnostics |
| `adasteer/joint_recovery.json` | AdaSteer joint credit, paired tables, ordinal agreement |
| `adasteer/surface_qc.json` | AdaSteer stored-text QC counts |
| `steermoe/transition_aggregate.json` | SteerMoE transitions and exact-item transport |
| `steermoe/english_progression.json` | SteerMoE English reference panel |
| `steermoe/joint_recovery_qc.json` | SteerMoE joint credit, ordinal agreement, native transport, QC |
| `steermoe/ar_v2_recovery.json` | Separate SteerMoE Arabic v2 judgments (Appendix E.7) |
| `safenudge/joint_recovery.json` | SafeNudge joint credit, ordinal agreement, severity histograms |
| `safenudge/surface_qc.json`, `safenudge/replay.json` | SafeNudge stored-text QC, lineage and replay counts |
| `figures/empirical_display.json` | Display template for Figures 4-7 (values are recomputed; keys use an older figure numbering) |
| `codebook/measurement_contract.json` | Post-hoc measurement codebook |
| `config/*.json` | Inputs selected for `audit/bounds.py` and `audit/sensitivity.py` |
| `diagnostics/tokenizer_decode.json` | Recorded tokenizer diagnostic (not rebuilt) |

Compared with the study files, provenance fields that point to private files
(commit IDs, paths, manifests, timestamps, account settings) were removed and a
few internal labels were renamed. All numbers, censuses, estimand and
score-family identifiers are unchanged. `sha256` fields inside the files refer
to the original artifacts; these copies are covered by `SHA256SUMS`.
