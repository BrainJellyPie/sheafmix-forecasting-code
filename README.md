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
  sheaf_models.py               SheafMix layer, CI backbone, controlled variants, and gate variants
  baselines.py                  adapters around the official baseline code
  extra_baselines.py            LIFT in the form of LightMTS
  stgnn.py                      DCRNN, STGCN, Graph WaveNet, AGCRN, and MTGNN on the shared windows and targets
  run_all_sheaf_experiments.py  experiments of the main comparison
  run_seed_rule.py              three-seed evaluation under the seed rule of the Supplementary Material
  run_revision.py               three-seed comparison, graph models, LIFT, gate variants, and controlled variants
  run_synthetic.py              synthetic benchmark with known channel groups
  run_synthetic_ext.py          extended synthetic benchmark (one factor of the base design changed at a time)
  run_efficiency_rev.py         training-step time and peak memory versus the number of channels
  aggregate.py, aggregate_hd.py result collection and model selection of the main comparison
  analysis_revision.py          three-seed results, significance tests, regimes, correlation shift, and gate variants
  analysis_lags.py              lead-lag structure of strongly related channel pairs
  interp.py, interp_hd.py       analysis of the learned sheaves
  make_tables.py, plot_revision.py  tables and figures from the result files
configs/final_config.json       configuration of SheafMix and of the controlled variants
data/                           place the datasets here (see below)
ext/                            place the baseline repositories here (see below)
```

## Requirements

Tested with Python 3.13, PyTorch 2.14 and 2.15, NumPy 2.5, pandas 3.0, SciPy 1.18, and scikit-learn 1.9.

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
| Road graphs of PEMS04 and PEMS08 | `data/pems/PEMS04_adj.csv`, `data/pems/PEMS08_adj.csv` (columns `from_id`, `to_id`, `cost`) |

Weather, Solar, ECL, and Traffic are distributed with the long-term forecasting benchmarks of Autoformer and the
Time-Series-Library. The PEMS files are the traffic flow recordings released with STSGCN, of which the first feature is used,
and the road graphs are the distance lists released with the same recordings.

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
| `LIFT` | https://github.com/SJTU-DMTai/LIFT |
| `DCRNN` | https://github.com/chnsh/DCRNN_PyTorch |
| `STGCN` | https://github.com/hazdzz/STGCN |
| `GWN` | https://github.com/nnzhan/Graph-WaveNet |
| `AGCRN` | https://github.com/LeiBAI/AGCRN |
| `MTGNN` | https://github.com/nnzhan/MTGNN |

## Running the experiments

All commands run from `code/`. Results are written to `results_fullval/` next to `code/` unless `SHEAF_RES` names another
folder. The result of every experiment is added to the result file of its group when it finishes, so an interrupted group
continues where it stopped. The seed of every experiment is defined in the runners.

```
# comparison with published models and controlled variants on the eight benchmarks
python run_all_sheaf_experiments.py hd
# further seeds at the first horizon, component ablation, sensitivity, and channel subsets of ECL
python run_all_sheaf_experiments.py hd_seeds,hd_ablation,hd_sens,hd_scale
# seed rule of the Supplementary Material (model, benchmark, horizon, seed)
python run_seed_rule.py SheafMix PEMS08 12 1
# three seeds, graph models, longer schedule, LIFT, gate variants, controlled variants, and synthetic variants
python run_revision.py rv_seeds,rv_core2,rv_stgnn,rv_stdir,rv_stlong,rv_lift,rv_var,rv_var2,rv_ctrl,rv_clust,rv_syn,rv_syn2,rv_syn3,rv_syn4
# synthetic benchmark
python run_synthetic.py
# training-step time and peak memory versus the number of channels
EFF_CYCLE=168 python run_efficiency_rev.py
# result tables, figures, and analysis of the learned sheaves
python aggregate_hd.py
python interp_hd.py
python make_tables.py ../tables lags syn seeds stgnn dynamic ctrl syn2 syn3 syndyn cost
python plot_revision.py ../figures synthetic dynamic cost
```
