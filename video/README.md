
# OTTO Session-Based Recommendation System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-Data%20Processing-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-EE4C2C?logo=pytorch&logoColor=white)
![Word2Vec](https://img.shields.io/badge/Word2Vec-Embeddings-green)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

## Project Overview

This project implements a large-scale session-based recommendation system for e-commerce platforms, inspired by the OTTO Multi-Objective Recommender System competition.

The objective is to predict the next products a user is likely to interact with during a browsing session.

The system addresses three recommendation tasks:

- **Clicks:** Predict the next product a user will click.
- **Carts:** Predict products that will be added to the shopping cart.
- **Orders:** Predict products that will be purchased.

The solution combines statistical candidate generation, behavioral features, Word2Vec embeddings, and GPU-accelerated XGBoost models.

## Project Objectives

- Process large-scale e-commerce interaction data.
- Capture relationships between products using co-visitation matrices.
- Generate relevant recommendation candidates.
- Learn product representations using Word2Vec.
- Rank candidates using supervised machine learning.
- Optimize computational performance and memory consumption.
- Generate personalized Top-20 recommendations for each interaction type.

## System Architecture

The following diagram illustrates the initial recommendation pipeline based on 10 features and three XGBoost models.

![System Architecture](docs/architecture.webp)

The extended pipeline introduces additional co-visitation matrices, Word2Vec embeddings, and up to 34 features.

## Dataset

The project uses the dataset from the OTTO Multi-Objective Recommender System competition.

Dataset source:

https://www.kaggle.com/competitions/otto-recommender-system/data

The dataset contains anonymous user sessions and product interactions.

Each event includes:

| Field | Description |
|---|---|
| session | Unique session identifier |
| aid | Product identifier |
| ts | Interaction timestamp in milliseconds |
| type | Interaction type |

Interaction types are encoded as follows:

| Interaction | Encoding |
|---|---:|
| Clicks | 0 |
| Carts | 1 |
| Orders | 2 |

The training dataset contains approximately 216 million interaction records.

The test dataset contains truncated sessions for which future interactions must be predicted.

Raw datasets are not included in this repository due to their size and distribution conditions.

## Methodology

### 1. Data Preprocessing

The raw JSONL datasets are converted into Parquet files using Polars.

Main operations:

- Chunk-based JSONL reading.
- Session event extraction.
- Data type optimization.
- Interaction type encoding.
- Parquet serialization.
- Memory-efficient processing.

### 2. Candidate Generation

Instead of ranking every product in the catalog, the system generates a smaller set of relevant candidates.

Candidate sources include:

- Recently viewed products within the session.
- General product co-visitation.
- Purchase-oriented co-visitation.
- Cart-to-cart and purchase-related associations.
- Short-term sequential interactions.
- Word2Vec nearest neighbors.
- Product popularity as a fallback.

The extended pipeline generates up to 80 candidates per session.

### 3. Co-visitation Matrices

Co-visitation matrices capture relationships between products that appear together within user sessions.

| Matrix | Description |
|---|---|
| CV | General product co-visitation within 24 hours |
| CVB | Purchase-oriented co-visitation |
| B2B | Associations between cart and order events |
| Short | Directed sequential interactions within one hour |
| W2V | Product similarity based on Word2Vec embeddings |

The matrices are computed in chunks to reduce memory consumption.

### 4. Word2Vec Embeddings

Word2Vec learns dense product representations from sequences of user interactions.

Configuration:

| Parameter | Value |
|---|---:|
| Architecture | Skip-gram |
| Embedding dimension | 64 |
| Context window | 5 |
| Minimum count | 5 |
| Negative samples | 5 |
| Epochs | 3 |

The recorded vocabulary contains approximately 1.56 million products.

PyTorch is used to accelerate cosine similarity calculations on the GPU.

### 5. Feature Engineering

The project progressively introduces three feature sets:

- V1: 10 features.
- V2: 22 features.
- V3b: 34 features.

Features include:

- Number of clicks, carts, and orders.
- Interaction recency.
- First and last interaction positions.
- Last interaction type.
- Session length and duration.
- Product popularity.
- Cart and order rates.
- Product interaction frequency.
- Co-visitation scores.
- Normalized candidate scores.
- Number of candidate sources.
- Word2Vec similarity scores.

### 6. Machine Learning

Three independent XGBoost binary classification models are trained:

| Model | Objective |
|---|---|
| Clicks model | Predict relevant click candidates |
| Carts model | Predict relevant cart candidates |
| Orders model | Predict relevant purchase candidates |

The predicted probabilities are used to rank products independently for each recommendation task.

Training techniques include:

- GPU acceleration using CUDA.
- Histogram-based tree construction.
- Early stopping.
- Binary logistic objective.
- QuantileDMatrix for memory optimization.
- Session-based train, validation, and holdout splitting.

The V2 and V3b experiments use a 70/10/20 split.

### 7. Recommendation Generation

For each session:

1. Generate candidate products.
2. Compute candidate features.
3. Predict relevance scores.
4. Rank candidates by predicted probability.
5. Select the Top-20 products for each interaction type.

## Evaluation Metric

The system is evaluated using Weighted Recall@20.

```math
Score = 0.1 \times Recall_{clicks}@20
      + 0.3 \times Recall_{carts}@20
      + 0.6 \times Recall_{orders}@20
```

| Interaction | Weight |
|---|---:|
| Clicks | 10% |
| Carts | 30% |
| Orders | 60% |

The metric prioritizes purchase predictions.

## Experimental Results

The following results were recorded on the same local holdout set containing 39,978 sessions.

| Model | Clicks Recall | Carts Recall | Orders Recall | Weighted Score |
|---|---:|---:|---:|---:|
| Heuristic Baseline | 0.5228 | 0.4029 | 0.6179 | 0.5439 |
| XGBoost V2 | 0.5289 | 0.4110 | 0.6445 | 0.5629 |
| XGBoost V3b + Word2Vec | **0.5382** | **0.4172** | **0.6457** | **0.5664** |

The V3b model achieves:

- A weighted Recall@20 of 56.64%.
- An improvement of 2.25 percentage points over the heuristic baseline.
- An improvement of 0.35 percentage points over XGBoost V2.

These are local validation results, not official Kaggle leaderboard scores.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Polars | Large-scale data processing |
| PyArrow | Columnar data ecosystem |
| NumPy | Numerical computing |
| Pandas | Submission analysis |
| XGBoost | Candidate scoring and ranking |
| Gensim | Word2Vec training |
| PyTorch | GPU-accelerated similarity computation |
| Parquet | Efficient data storage |
| Jupyter Notebook | Experimentation |
| CUDA | GPU acceleration |

## Repository Structure

```text
otto-session-based-recommender/
├── codePython_Projet.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── docs/
│   └── architecture.webp
└── data/
    └── .gitkeep
```

## Installation

### Prerequisites

- Python 3.11
- Git
- JupyterLab
- Sufficient RAM and disk space
- CUDA-compatible NVIDIA GPU for the GPU-based experiments

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/otto-session-based-recommender.git
cd otto-session-based-recommender
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build if required by your hardware.

See:

https://pytorch.org/get-started/locally/

### Download the Dataset

Download the dataset from the official Kaggle competition and place the files in the data directory.

```text
data/
├── train.jsonl
└── test.jsonl
```

### Run the Notebook

```bash
jupyter lab
```

Open `codePython_Projet.ipynb`.

Run the preprocessing and candidate-generation stages before the corresponding model-training experiments.

The notebook contains multiple experimental versions. Some cells are alternative implementations or depend on previously generated artifacts.

## Output Format

The submission format contains two columns:

```csv
session_type,labels
12899779_clicks,59625 1854910 894169 ...
12899779_carts,59625 637538 894169 ...
12899779_orders,59625 894169 637538 ...
```

The V1 and V2 XGBoost submission files were verified to contain:

- 1,671,803 sessions.
- 5,015,409 prediction rows.
- 20 product identifiers per prediction row.

Generated submission files are excluded from version control.

## Current Limitations

- High computational and memory requirements.
- GPU-dependent experiments.
- Notebook-based experimental workflow.
- Some co-visitation statistics include observed test-session interactions.
- Local validation results should not be interpreted as official leaderboard scores.
- V3b training is implemented, but its final submission-generation stage is not completed in the provided notebook.

## Future Improvements

- Refactor the notebook into modular Python scripts.
- Implement a fully automated training and inference pipeline.
- Complete V3b submission generation.
- Explore learning-to-rank objectives.
- Experiment with Transformer-based sequential recommendation.
- Integrate MLflow for experiment tracking.
- Develop a FastAPI recommendation service.
- Add Docker support and automated tests.

## Acknowledgments

- OTTO and Kaggle for the recommendation dataset.
- The open-source Python and machine learning communities.

## References

- OTTO Competition: https://www.kaggle.com/competitions/otto-recommender-system
- Polars: https://docs.pola.rs/
- XGBoost: https://xgboost.readthedocs.io/
- PyTorch: https://pytorch.org/
- Gensim: https://radimrehurek.com/gensim/
