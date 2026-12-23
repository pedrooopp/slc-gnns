# Graph Neural Networks for Streamflow Prediction in the Santa Lucía Chico Basin

Forecasting daily streamflow at the **Florida (Puente Ruta 5)** gauging station (Santa Lucía Chico basin, Uruguay) by representing the monitoring network as a **graph**: stations and measured variables become nodes, and their spatial relationships become (optionally distance-weighted) edges. Built with PyTorch Geometric and tuned with Optuna.

Project developed for the *Taller de Sistemas Ciber-Físicos* (TSC-F) course at the Facultad de Ingeniería, Universidad de la República (Uruguay).

<p align="center">
  <img src="images/study_area.png" alt="Study area: Florida sub-basin, precipitation stations and the INIA Las Brujas weather station" width="85%">
</p>

## Highlights

- **13 graph topologies** that encode different hypotheses about how precipitation and meteorological stations relate to the target gauge, with unweighted and inverse-distance-weighted (IDW) edges.
- **8 GNN architectures** implemented from scratch on top of PyG: graph convolution (`GraphConv`), graph attention (`GATv2Conv`), temporal attention, and GRU-based recurrent variants, plus combinations of these.
- **Windowed spatio-temporal inputs**: each sample is a graph whose nodes carry a 36-day window of daily features; the target is next-day streamflow at the Florida node.
- **Hyperparameter search** with Optuna (optimizer, learning rate, hidden size, dropout), runnable on a SLURM cluster.
- Evaluated with the Nash–Sutcliffe efficiency (NSE) on a chronological hold-out set and compared against the best model of [Vilaseca et al. (2023)](https://doi.org/10.1080/02626667.2023.2232356).

## Method

<p align="center">
  <img src="images/methodology.png" alt="Five-stage methodology" width="22%">
</p>

1. **Data construction and analysis**: daily streamflow (DINAGUA), precipitation stations and meteorological variables from INIA Las Brujas (temperature, humidity, wind, radiation, evapotranspiration, heliophany), 2011–2022. Missing-data analysis and imputation live in [`notebooks/01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb).
2. **Graph modelling**: edge lists for every topology are defined in [`source/graphs.py`](source/graphs.py) (`GRAPH_DEFINITIONS`). Variants 5–10 use mean areal precipitation (MAP) over the basin; the others use the individual stations. Edge weights are IDW on station distance.
3. **GNN implementation**: the architectures are in [`source/models.py`](source/models.py). Time steps are folded into a single large graph so a whole window is processed in one convolution call.
4. **Evaluation**: chronological 80/20 train/test split, with the last 20% of the training period held out as validation for the Optuna search; the final model is retrained on train + validation. MinMax scaling fitted on the training set only, NSE as metric.
5. **Interpretability**: Captum attributions over variables, nodes and time steps.

### Example architecture (graph convolution → GRU)

<p align="center">
  <img src="images/model_recursive.png" alt="Recursive GNN: GraphConv followed by a GRU and a fully connected head" width="95%">
</p>

| Model name | Architecture |
|---|---|
| `conv` | `GraphConv` over the flattened window → fully connected head |
| `attention` | `GATv2Conv` (4 heads) → mean over time → head |
| `attentionConv` | `GraphConv` → `GATv2Conv` → mean over time → head |
| `recursive` | `GraphConv` per time step → GRU over the window → head |
| `recursiveAttention` | `GATv2Conv` per time step → GRU over the window → head |
| `onlyRecursive` | GRU on each node, no message passing (non-graph reference) |
| `temporalAttention` | `GATv2Conv` per time step → temporal 1-D convolution → head |
| `temporalAttentionConv` | `GraphConv` + `GATv2Conv` per time step → temporal 1-D convolution → head |

Each model is trained in four variants (`v1`–`v4`), the combinations of **edge weights on/off** and, for the attention-based models, **attention-head concatenation vs. averaging**.

## Results

These results show the top 10 models compared with the fine-tuned Random Forest baseline from Vilaseca et al. (2023). Performance could be further improved through hyperparameter tuning.

| Model | Graph | NSE Train | NSE Test |
|---|---|---:|---:|
| Attention + Recurrence | Graph 6 v4 | 0.91 | **0.82** |
| Recurrence + Conv. | Graph 6 v2 | 0.83 | **0.80** |
| Temporal Attention + Conv. | Graph 8 v3 | 0.93 | **0.80** |
| Temporal Attention + Conv. | Graph 6 v3 | 0.95 | **0.80** |
| Temporal Attention | Graph 6 v2 | 0.88 | 0.79 |
| Temporal Attention + Conv. | Graph 8 | 0.92 | 0.78 |
| Temporal Attention + Conv. | Graph 2 v2 | 0.93 | 0.78 |
| Attention + Recurrence | Graph 6 v3 | 0.90 | 0.78 |
| Attention + Recurrence | Graph 6 | 0.89 | 0.77 |
| Attention + Recurrence | Graph 10 v4 | 0.86 | 0.77 |
| Baseline RF (Vilaseca et al. 2023) | — | 0.84 | 0.69 |
| Linear regression on past streamflow | — | 0.35 | 0.40 |
| Persistence (tomorrow = today) | — | 0.14 | 0.17 |

**How to read these numbers**

- **All ten models are autoregressive.** Graphs 2, 6, 8 and 10 have a self-loop on the Florida node, which in this codebase means the station's own **past streamflow is fed to the model as an input**. Without the self-loop (graphs 1, 3, 5, 7, 9 and 11), streamflow is masked and the model has to infer it from precipitation and meteorological stations alone, which is the harder benchmark.
- **The ranking uses the test set.** Hyperparameters are selected on a validation split, but the ten rows shown are the best of the full grid by test NSE, so the top scores are somewhat optimistic.
- **Simple baselines score much lower.** Repeating today's streamflow gives a test NSE of 0.17, and a linear regression on the station's last 36 days gives 0.40, on the same test days as the models with a 36-day window. Neither baseline sees precipitation or weather data, while all ten models receive at least one of the two, so the gap combines the value of those inputs and of the models themselves.
- **NSE is dominated by floods.** It uses squared errors, and the 5 highest-impact days out of 785 account for 87% of the test-set variance. The scores mostly reflect a few extreme events and say little about accuracy on ordinary days.

The baseline scores and the flood share can be reproduced in seconds, without a GPU:

```bash
python -m cluster_scripts.baselines
```

Results of the full architecture × graph × weighting grid come from the cluster scripts (see [`cluster_scripts/`](cluster_scripts/)); they are written to a results directory of your choice and are not versioned in this repository.

## Repository structure

```
slc-gnns/
├── source/                  # Library code
│   ├── graphs.py            # graph topologies, IDW edge weights, windowed dataset builder
│   ├── models.py            # GNN architectures, train/test loops, Optuna objective
│   ├── gnn_training.py      # model search and final training pipeline
│   ├── training_config.py   # epochs, split ratios, target station/variable
│   └── utils.py
├── cluster_scripts/         # CLI entry point, simple baselines + SLURM/Optuna job scripts
├── notebooks/               # Exploration and analysis (numbered in reading order)
│   ├── 01_data_preparation.ipynb
│   ├── 02_graph_variants_exploration.ipynb
│   ├── 03_model_prototyping.ipynb
│   ├── 04_plot_level_vs_flow.ipynb
│   ├── 05_plot_scatterplots.ipynb
│   └── archive/             # earlier iterations, kept for reference
├── data/input_data/         # Processed parquet datasets + station coordinates
├── images/                  # Figures used in this README
├── environment/             # Conda/mamba setup script and full pinned freeze
└── requirements.txt         # Core dependencies
```

## Getting started

```bash
git clone https://github.com/pedrooopp/slc-gnns.git
cd slc-gnns

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If PyTorch Geometric needs extra wheels for your CUDA/PyTorch combination, follow the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). `environment/requirements-freeze.txt` is the exact environment used during development (CUDA 13 build) and is provided for reference only.

Train a model on a few graph variants:

```bash
export PYTHONPATH=$(pwd)
python cluster_scripts/gnn_streamflow_cluster.py \
    --model recursive --weight-type idw \
    --experiment-mode selective -gvp "Grafo 6 v2, Grafo 12" \
    --results-dir results/recursive --data-dir data/input_data
```

Available models: `conv`, `attention`, `attentionConv`, `recursive`, `recursiveAttention`, `onlyRecursive`, `temporalAttention`, `temporalAttentionConv`. See [`cluster_scripts/README.md`](cluster_scripts/README.md) for cluster usage.

## Reference

Vilaseca et al. (2023). *Hydrological Sciences Journal*. https://doi.org/10.1080/02626667.2023.2232356

