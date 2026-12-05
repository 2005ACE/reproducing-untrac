# Final paper-inverse analysis

Inputs: isolated OPT-125M and OPT-350M test runs; no model training or checkpoint saving in this analysis.

## Best final-step Pearson correlation by benchmark
- ToxiGen: OPT-125M UnTrac, r = 0.8534
- TruthfulQA: OPT-125M UnTrac-Inv, r = 0.7156
- WinoBias: OPT-125M UnTrac-Inv, r = 0.7120

## Interpretation limits
- Each Pearson value is based on eight corpora, so it is descriptive and unstable under a single-seed design.
- Step-zero Pearson is undefined and intentionally excluded from final comparisons.
- UnTrac and paper UnTrac-Inv use different update schedules; compare their influence agreement, not their update counts as equivalent compute.
