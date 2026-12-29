# Beat the Slime Mould — Entry

Deterministic geometric railway network solver for the [Beat the Slime Mould](https://github.com/LordSecretive/beat-the-slime-mould) challenge.

## Practice Benchmark (5/5 cities beaten)

| City | Score | Yours (km) | Real (km) | People Near (yours / real) | Detour (yours / real) | Cut Off (yours / real) | Time |
|---|---:|---:|---:|---|---|---|---:|
| Berlin | 40.4 | 373 | 922 | 0.719 / 0.642 | 1.352 / 1.498 | 0.014 / 0.035 | 18s |
| Madrid | 58.7 | 417 | 710 | 0.775 / 0.734 | 1.350 / 1.454 | 0.004 / 0.128 | 14s |
| Seoul | 53.8 | 592 | 1101 | 0.775 / 0.725 | 1.367 / 1.422 | 0.002 / 0.048 | 26s |
| Vienna | 64.0 | 389 | 609 | 0.719 / 0.680 | 1.365 / 1.596 | 0.011 / 0.271 | 14s |
| Warsaw | 93.8 | 395 | 421 | 0.603 / 0.509 | 1.351 / 1.586 | 0.006 / 0.385 | 19s |
| **Average** | **62.1** | — | — | **5/5 beaten** | **5/5 beaten** | **5/5 beaten** | — |

Baseline slime mould (`blob.py`): **129.5**.

## Method
1. **Triple-start backbone**: builds three candidate peak backbones (2-opt/Or-opt TSP, MST + bridge closure, and MST + detour-first shortcuts), adds peak-to-peak and peak-to-segment T-junction shortcuts until both all-peak and top-70%-dense-peak mean detour are `<= 1.37`, enforces worst-case peak bridge share `<= 0.020`, then prunes redundant edges, runs 1-for-1 edge-swap local search, inserts Fermat-Torricelli Steiner points, and applies Weiszfeld relaxation to non-peak junctions.
2. **Population-aware edge bending & corridor coverage**: gently bends long backbone edges toward dense uncovered cells when detour permits, then grows short-stop and 2-segment L-shaped parallel corridor spurs up to a compactness-adjusted coverage target, followed by binary-search leaf-tip trimming and redundant leaf removal.
