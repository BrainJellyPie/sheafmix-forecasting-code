# SheafMix

Code for the experiments of the manuscript "Learned Cellular Sheaves over Channels for Multivariate Time Series Forecasting".
SheafMix is a channel-mixing layer that learns a cellular sheaf over the channels of a multivariate series. Each channel
receives an orthonormal frame that projects its embedding onto a few shared coordinates, and each pair of channels exchanges
information along every shared coordinate through a learned gate.

This archive contains the experiment code only. Datasets, baseline repositories, and results are not included.

## Layout

```
code/
  common.py                     data pipeline, splits, training and evaluation loop
  sheaf_models.py               SheafMix layer, CI backbone, and the controlled variants
  baselines.py                  adapters around the official baseline implementations
  run_all_sheaf_experiments.py  job runner for all experiment groups
  run_rerun_early.py            repeated runs of the protocol rule in Appendix B
  run_synthetic.py              synthetic benchmark with known channel groups
  run_efficiency.py             training-step time and peak memory versus channel count
  aggregate.py, aggregate_hd.py result collection and model selection
  interp.py, interp_hd.py       analysis of the learned sheaves
configs/final_config.json       configuration of SheafMix and of the controlled variants
data/                           place the datasets here (see below)
ext/                            place the baseline repositories here (see below)
```

## Requirements

Tested with Python 3.13, PyTorch 2.14, NumPy 2.5, pandas 3.0, SciPy 1.18, and scikit-learn 1.9.

```
pip install -r requirements.txt
```

## Data

Download the datasets from their original sources and place them as follows.

| Benchmark | File |
|---|---|
| Weather | `data/weather.csv` |
| Solar | `data/solar_AL.txt` |
| ECL | `data/electricity.csv` |
| Traffic | `data/traffic.csv` |
| PEMS03, PEMS04, PEMS07, PEMS08 | `data/pems/PEMS03.npz`, `data/pems/PEMS04.npz`, `data/pems/PEMS07.npz`, `data/pems/PEMS08.npz` |

Weather, Solar, ECL, and Traffic are distributed with the long-term forecasting benchmarks of Autoformer and the
Time-Series-Library. The PEMS files are the traffic flow recordings released with STSGCN, of which the first feature is used.

## Baselines

The baselines run with the code of their original releases. Clone each repository into `ext/` under the directory name below.

| Directory in `ext/` | Repository |
|---|---|
| `tslib` | https://github.com/thuml/Time-Series-Library |
| `SOFTS` | https://github.com/Secilia-Cxy/SOFTS |
| `TQNet` | https://github.com/ACAT-SCUT/TQNet |
| `CycleNet` | https://github.com/ACAT-SCUT/CycleNet |
| `DUET` | https://github.com/decisionintelligence/DUET |
| `RTSF` | https://github.com/plumprc/RTSF |
| `FITS` | https://github.com/VEWOXIC/FITS |
| `SparseTSF` | https://github.com/lss-1138/SparseTSF |
| `xPatch` | https://github.com/stitsyuk/xPatch |
| `TimeKAN` | https://github.com/huangst21/TimeKAN |

## Running the experiments

All commands run from `code/`. Results are written to `results_fullval/` next to `code/`. The runner keeps a resumable job
queue, so several processes with different tags can share one experiment group.

```
# comparison with published models and controlled variants on the eight benchmarks
python run_all_sheaf_experiments.py hd worker0
# further seeds at the first horizon, component ablation, sensitivity, and channel subsets of ECL
python run_all_sheaf_experiments.py hd_seeds,hd_ablation,hd_sens,hd_scale worker0
# repeated runs of the protocol rule (model, benchmark, horizon, seed)
python run_rerun_early.py SheafMix PEMS08 12 1
# synthetic benchmark
python run_synthetic.py worker0
# training-step time and peak memory versus channel count
EFF_CYCLE=1 python run_efficiency.py
# result tables and analysis of the learned sheaves
python aggregate_hd.py
python interp_hd.py
```
