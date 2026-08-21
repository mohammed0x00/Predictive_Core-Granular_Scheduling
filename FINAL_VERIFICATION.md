# Final verification record

Verification date: 2026-08-19. Commands were run from the project root unless
noted otherwise.

## Automated checks

- `python -m unittest discover -s tests -v`: **30 tests passed**.
- `python experiments/generate_plots.py`: regenerated every plot declared in
  the module's input-CSV/function/output-PNG manifest.
- Paper citation audit: 23 cited keys, 0 missing keys; compiled log contains 0
  undefined-citation or undefined-reference diagnostics.
- The final 22-page PDF was generated with the official IEEEtran journal class
  v1.8b and IEEEtran bibliography style v1.14; all PDF fonts are embedded.
- The paper's `references.bib` and the supplied corrected bibliography have the
  same SHA-256 digest:
  `81dd2073bbf1c659cd8719daf52e9a71666a65281c5385a7b1849cc2317cf014`.

## Evidence counts

| Evidence | Rows / executions |
|---|---:|
| Main raw DES | 3,050 |
| Ablation raw DES | 2,640 |
| Realism impact raw DES | 2,100 |
| Realism decomposition raw DES | 480 |
| 1D sensitivity DES | 900 |
| 2D sensitivity DES | 500 |
| Azure trace raw DES | 154 |
| Flash-wave audit DES | 40 |
| **Total DES executions** | **9,864** |
| Actual scheduler-overhead trials | 1,200 |

The maximum reported P99 SEM is 0.470 s in the main battery, 0.484 s in the
ablation battery, and 0.451 s in the Azure battery. The flash audit stores 160
region-level rows (five schedulers, eight seeds, four reported regions) derived
from 40 simulator executions.

## Scope

The evidence comprises synthetic discrete-event simulation, Azure trace-driven
discrete-event simulation, and a Python real-process prototype. No Knative,
OpenFaaS, Azure Functions, or other production serverless deployment was run.
