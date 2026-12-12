# DUET-ISAC

Code for the article "DUET-ISAC: Fidelity–Throughput Co-Design of Learnable Subcarrier Allocation for
Photoplethysmogram Digital Twin Synthesis in 6G Integrated Sensing and Communication".

DUET-ISAC learns, jointly with a PPG synthesis network, which OFDM subcarriers to sense, at which sensing
period (100, 50 or 25 Hz) and how much of a throughput budget to spend. Each subcarrier is priced by the
downlink capacity it would carry; budget-feasible rounding, a Lagrangian dual update and a token bucket keep
the sensing-induced rate loss within the budget.

All files sit in one folder.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (NumPy, SciPy, pandas, PyTorch, wfdb, Matplotlib).
A CPU is enough: one fold of all methods takes about 45 min on two cores.

## Data

The physiology comes from the BIDMC PPG and Respiration dataset on PhysioNet
(https://physionet.org/content/bidmc/1.0.0/). Download and unpack the release, and set `BIDMC_DIR` to the
folder that holds the WFDB records `bidmc01` to `bidmc53`. No radio data is shipped: the semi-synthetic ISAC
benchmark is generated from these recordings.

## Files

| File | Purpose |
|---|---|
| `radio_sim.py` | Record loader, physiology-to-chest-displacement model, shared radio constants |
| `duet_sim.py` | DUET channel: moving multipath echo cluster, interference bursts, downlink capacity per subcarrier |
| `build_duet.py` | Generates the benchmark for all records |
| `data.py` | Subject list, session and window geometry |
| `vmodels.py` | Building blocks (dilated residual blocks, 1-D U-Net) |
| `duet_models.py` | Rate-loss model, synthesis network, budget-feasible rounding, gate, learnable allocator |
| `duet_train.py` | Folds, pretraining, search-and-commit training, token-bucket deployment, all compared allocations |
| `metrics.py` | Waveform, heart-rate and PPG-foot metrics on stitched test sessions |
| `duet_analyse.py` | Subject-level metrics, Wilcoxon/Holm statistics, Pareto fronts, hypervolume, learned patterns |
| `duet_channel.py` | Model-free coherence and SNR-stability analysis of the benchmark channel |
| `duet_extra.py` | Per-fold means and tests on secondary metrics |
| `duet_neff.py` | Effective number of independent subcarriers per allocation |
| `duet_cost.py` | Parameters, multiply-accumulates and single-thread CPU latency |
| `duet_figs.py`, `fig_arch.py` | Result figures and architecture diagram (grayscale) |
| `run_analysis.py` | Runs every analysis above and draws all figures |

## Reproduce

```
export BIDMC_DIR=/path/to/bidmc-ppg-and-respiration-dataset-1.0.0
export CS_WORKDIR=$PWD
python build_duet.py                 # benchmark (about 1 min)
python duet_train.py 0 1 2 3 4       # all allocations, budgets and folds
python run_analysis.py               # results/*.json and figures/
python fig_arch.py                   # architecture diagram
```

Each configuration writes `<method>_r<period>_e<budget>_f<fold>.npz` to `.cache/druns/` with the test
outputs, masks, periods and realised rate losses; a rerun skips finished configurations.

## Licence

MIT, see `LICENSE`.
