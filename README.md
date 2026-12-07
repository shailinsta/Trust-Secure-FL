# ZT-TrustFed — TrustSec-FL

Reference implementation and supplementary material for the manuscript
**"TrustSec-FL: Adaptive Multi-Factor Zero-Trust Aggregation for Robust Federated Intrusion Detection under Adversarial Client Conditions"**
(N. S. Alshammari, S. Mishra, Majmaah University).

TrustSec-FL scores every client update (local accuracy, F1, and a risk term made of cosine distance, loss variance and divergence from the coordinate-wise median), drops updates below the adaptive threshold `mean − 0.5·std`, and aggregates the rest in a trust-weighted way. It is compared with FedAvg on CIDDS-001, NF-CSE-CIC-IDS2018, NF-ToN-IoT and UNSW-NB15.

## DOI
_Placeholder — replace with the real Zenodo DOI after the release is archived. Do not type a DOI by hand._

`[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)`

## Repository layout
```
ZT-TrustFed/
├── code/        trustsec_fl_parallel.py  (parallel runner, used for the reported results)
│                trustsec_fl_dgx_spark.py (sequential runner, same experiment grid)
├── figures/     Figures 1–12 of the manuscript (multi-panel figures are split into _partN files)
├── tables/      Tables 1–12 of the manuscript as CSV
├── results/     worker_benchmark.csv (worker-scaling benchmark)
├── logs/        console logs of the two runs (run 2 = resumed NF-CSE-CIC-IDS2018 run, see Section 5.1)
├── requirements.txt, CITATION.cff, .zenodo.json
```

## Reproducing the experiments
The datasets are **not** included; obtain them from their official sources and place the Parquet/CSV files in one folder:
`cidds-001-openstack.parquet`, `NF-CSE-CIC-IDS2018.parquet`, `NF-ToN-IoT.parquet`, `UNSW_NB15_training-set.parquet`.

```bash
pip install -r requirements.txt
# optional: worker benchmark
python code/trustsec_fl_parallel.py --data-dir . --require-gpu --benchmark-workers 1 4 6 8 10 12
# full grid (390 trials; ~8.9 h summed trial time on one NVIDIA GB10 with 8 workers)
python -u code/trustsec_fl_parallel.py --data-dir . --require-gpu --workers 8
```
Defaults match the paper: 6 clients (10 in Byzantine runs), 10 rounds, 5 local epochs, Adam lr 1e-3, batch 32, κ = 0.5, seeds 11/22/33/44/55. Finished trials are checkpointed to `trustsec_results_parallel/shards/`, so an interrupted run resumes by re-running the same command. A merge step writes the round-level, seed-level, significance, trust, communication and cross-dataset tables and the figures.

## Notes and limitations (as in the paper)
Binary labels, IID client partitions, simulated clients on one GPU, five seeds (no Wilcoxon test can reach p < 0.05), UNSW-NB15 baseline uninformative, DP and FGSM experiments inconclusive.
