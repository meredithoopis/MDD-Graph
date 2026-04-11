# Graph for Mispronunciation Detection and Diagnosis

This repository contains implementations for **Mispronunciation Detection and Diagnosis (MDD)** using **graph-based linguistic modeling** on top of an acoustic encoder. The project explores how phoneme relations, especially **language-specific confusion patterns**, can improve MDD performance.

## Overview

This repository includes code for:
* building phoneme graphs
* loading and preprocessing data
* training graph-based MDD models
* running inference on trained checkpoints
* computing graph statistics and analysis

---

### File description

#### `create_graph.py`

Builds the phoneme graph used by the model.

Depending on the branch or experiment setting, this file may create:

* a **categorical phoneme graph**
* a **statistical confusion graph**
* a **language-specific graph for each L1**

Use this script before training if your experiment requires precomputed graph files.

#### `dataloader.py`

Defines the dataset class, tokenization utilities, feature extraction, vocabulary mapping, L1 mapping, and batching logic.

#### `gcn_model.py`

Contains the graph-based MDD model implementation.

Depending on the branch, this file may include:

* a baseline acoustic-linguistic model
* a categorical GCN-based MDD model
* an L1-conditioned model
* a language-specific graph model with one graph per L1

#### `train.py`

Main training script.

#### `inference.py`

Runs inference using a trained checkpoint.

#### `stat.py`

Utility script for statistics and graph analysis.

This may include:

* phoneme confusion counting
* graph edge statistics
* per-language phoneme substitution analysis

#### `download_data.sh`

Script for downloading or preparing required data files. Run this first if the dataset is not already available locally.

---

## Branches and Model Variants

This repository may contain multiple branches for different model designs.

### `main`

The main stable branch of the repository. Contains the main implementation of the domain-aware graph-based MDD model and latest cleaned code.

### Other branches

Oher branches may correspond to:

* **baseline models**
* **categorical graph models**
* **L1-conditioned embedding models**
* **statistical graph models**


## Installation

After cloning the repository, create and activate an environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the data and train the model: 

```bash
bash download_data.sh
python stat.py
python create_graph.py
python train.py
```

Run inference:

```bash
python inference.py
```









