# GWAS_eXML — Explainable Machine Learning for Bacterial Pangenome GWAS

[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Pipeline](https://img.shields.io/badge/Pipeline-Roary%20%2B%20scikit--learn%20%2B%20SHAP-indigo.svg)](#workflow)
[![Upstream](https://img.shields.io/badge/Upstream-BactSpadProk-brightgreen.svg)](https://github.com/BioStoicStician/BactSpadProk)

**GWAS_eXML** picks up where [BactSpadProk](https://github.com/BioStoicStician/BactSpadProk) stops. It takes a folder of Prokka annotations, runs **Roary** to build the pangenome, turns the gene presence/absence table into a labelled strain × gene matrix, benchmarks a panel of classifiers against a binary phenotype, and ranks the gene clusters behind those predictions with **SHAP**.

It is a machine-learning counterpart to a bacterial GWAS: instead of testing each gene for association one at a time, it fits models over the whole accessory genome and then asks each model which clusters it used. The **eXML** in the name is *explainable machine learning* — the SHAP stage is the point of the tool, not an appendix to it.

> **Free to Use:** released under the [MIT License](LICENSE) for academic, clinical, or commercial use.

---

## Workflow

```text
Fastq_Dirs/<sample>/ (*_R1.fastq.gz, *_R2.fastq.gz)
        │
        ▼   BactSpadProk  (SPAdes --careful, then Prokka)
Prokka_Annotated_Files/<prefix>.gff
        │
        ▼   Roary_Runner_Class        (roary -p -i -cd -f)
Roary_Output/gene_presence_absence.csv
        │
        ▼   Pangenome_Matrix_Class    (binary matrix, accessory filter, phenotype join)
strains x gene clusters  +  labels
        │
        ▼   Feature_Selector_Class    (XGBoost / random forest / extra trees ranks)
top-ranked gene clusters
        │
        ▼   Classifier_Benchmark_Class (out-of-fold metrics, feature sweep, stacking)
classifier_benchmark.csv
        │
        ▼   Shap_Ranker_Class         (TreeExplainer on the probability scale)
shap_importance.csv  +  per-class contributions
```

## Key Features

- **Picks up BactSpadProk output directly:** points at `Prokka_Annotated_Files/` by default, so the two tools chain with no file shuffling.
- **Reads either Roary table:** `gene_presence_absence.csv` or the binary `.Rtab`, with duplicate cluster names made unique rather than silently collapsed.
- **Loud joins:** the strain IDs come from GFF filenames and the phenotypes from a metadata CSV. The matcher prints both counts and the overlap, and refuses to continue on an empty or single-class match.
- **Out-of-fold metrics only:** every score comes from `cross_val_predict`, so no strain is ever scored by a model that trained on it. Scalers sit inside the fold.
- **Eleven classifiers plus stacking:** logistic regression, LDA, SVC, KNN, MLP, random forest, extra trees, AdaBoost, gradient boosting, and XGBoost / LightGBM / CatBoost when installed.
- **SHAP with an additivity check:** contributions are reported on the probability scale and verified against the model's own predictions before anything is ranked.
- **Named and unnamed clusters kept apart:** Roary's `group_*` clusters can be analysed as their own feature block, the way unannotated hits were treated in the source study.

---

## Installation

Roary comes from Bioconda, so a Conda environment is the straightforward route:

```bash
# 1. Create and activate the environment (installs Roary)
conda env create -f environment.yml
conda activate gwas_exml

# 2. Install the CLI
pip install -e .

# 3. Optional gradient-boosting backends
pip install -e ".[boosting]"

# 4. Verify the tools and libraries
gwas-exml check
```

The analysis stages need no Roary: with a `gene_presence_absence.csv` already in hand, `pip install -r requirements.txt` is enough.

---

## Inputs

**1. Annotated genomes** — a folder of Prokka `.gff` files. BactSpadProk writes these to `Prokka_Annotated_Files/`, one per strain, named after the strain.

**2. A phenotype table** — one row per strain, with an ID column matching the GFF filenames:

```csv
strain_id,phenotype,severity
VC_001,1,severe
VC_002,0,non_severe
VC_003,1,severe
```

Any binary column works. A two-value text column is encoded automatically; with more than two values, pass `--positive-label` to say which one is class 1.

---

## Usage

### 1. The whole pipeline in one command

```bash
gwas-exml run \
  --base-path /path/to/my_genome_project \
  --labels /path/to/phenotypes.csv \
  --label-column phenotype \
  --threads 16 \
  --top-features 20 \
  --out-dir results/
```

### 2. Stage by stage

**Pangenome only** (Roary over the BactSpadProk annotations):

```bash
gwas-exml roary --base-path /path/to/my_genome_project --threads 16 --identity 95
gwas-exml roary --base-path /path/to/my_genome_project --dry-run   # preview the command
```

**Feature matrix only:**

```bash
gwas-exml matrix \
  -r Roary_Output/gene_presence_absence.csv \
  -l phenotypes.csv \
  --min-fraction 0.05 --max-fraction 0.95 \
  -o results/
```

**Ranking and benchmark:**

```bash
gwas-exml train \
  -r Roary_Output/gene_presence_absence.csv \
  -l phenotypes.csv \
  --selector consensus --top-features 20 --folds 5 --stack 3 \
  -o results/
```

**SHAP ranking** (reuses `selected_features.csv` when `train` has already run):

```bash
gwas-exml explain \
  -r Roary_Output/gene_presence_absence.csv \
  -l phenotypes.csv \
  --explain-model RandomForest \
  -o results/
```

Restrict the analysis to one feature block with `--feature-set named` or `--feature-set unnamed`.

### 3. Outputs

| File | Contents |
|---|---|
| `feature_matrix.csv` | Labelled strain × cluster binary matrix |
| `importance_<model>.csv/.png` | Per-ensemble feature ranking |
| `classifier_benchmark.csv/.png` | Out-of-fold accuracy, precision, recall, F1, ROC AUC |
| `feature_sweep.csv/.png` | Score against number of clusters kept |
| `selected_features.csv` | Clusters carried into the models |
| `shap_importance.csv/.png` | Mean absolute SHAP per cluster, with Roary annotations |
| `shap_group_means.csv/.png` | Mean signed SHAP within each phenotype class |
| `shap_values.csv` | Per-strain SHAP contributions |

---

## Python API

```python
from gwas_exml import (
    Roary_Runner_Class, Pangenome_Matrix_Class,
    Feature_Selector_Class, Classifier_Benchmark_Class, Shap_Ranker_Class,
)

# 1. Pangenome from BactSpadProk annotations
runner = Roary_Runner_Class(base_path="/path/to/my_genome_project", threads=16)
runner.run()

# 2. Labelled feature matrix
pangenome = Pangenome_Matrix_Class(runner.presence_absence_path)
pangenome.load()
accessory = pangenome.accessory_matrix(min_fraction=0.05, max_fraction=0.95)
features, labels = pangenome.attach_labels("phenotypes.csv", label_column="phenotype", matrix=accessory)

# 3. Rank clusters
selector = Feature_Selector_Class(random_state=42)
selector.rank(features, labels)
selected = list(selector.consensus(n_features=20).index)

# 4. Benchmark, then stack the best three
benchmark = Classifier_Benchmark_Class(n_splits=5, random_state=42)
results = benchmark.evaluate(features[selected], labels)
benchmark.stack(features[selected], labels, n_base=3)

# 5. Explain
model_name, model = benchmark.fit_best(features[selected], labels, model_name="RandomForest")
ranker = Shap_Ranker_Class(model, features[selected])
ranker.explain()
ranking = ranker.top_table(n_features=20, annotation=pangenome.annotation)
group_means = ranker.group_means(labels, correct_only=True, group_names={0: "non-severe", 1: "severe"})
```

---

## Runnable example

The source isolates are not public, so `examples/` carries a generator instead. It writes a table with Roary's exact column layout, plants seven clusters with a real association to the phenotype, and leaves the rest random:

```bash
python examples/make_synthetic_roary.py --out-dir examples/synthetic_data
jupyter notebook examples/run_pipeline.ipynb
```

The notebook runs every stage and finishes by checking that the planted clusters came back at the top of the SHAP ranking, with the protective ones pointing the other way.

---

## Figures from the source analysis

The figures below come from `ML_pipeline_GWAS_v_2.ipynb`, the Colab notebook this tool was factored out of — all but the last are its saved outputs, unaltered. It analysed 51 *Vibrio cholerae* isolates — 17 of them graded clinically severe — over four feature blocks: Roary accessory genes, and core-genome SNPs split by whether the gene carrying them was named, hypothetical, or unannotated. They record what the original run produced; the tool reports its own numbers on new data.

### Accessory gene ranking

| XGBoost | Random forest | Extra trees |
|---|---|---|
| ![XGBoost relative importance for accessory genes](docs/accessory-genes-xgboost.png) | ![Random forest relative importance for accessory genes](docs/accessory-genes-random-forest.png) | ![Extra trees relative importance for accessory genes](docs/accessory-genes-extra-trees.png) |

The three ensembles pick different winners from the same matrix. XGBoost concentrates almost all of its importance on `hsdR_2`; the two bagged ensembles spread it across restriction-modification and efflux genes (`hsdM`, `mrr`, `mcrB`, `tetR`, `tetA`). Only the clusters that recur across all three — `hsdR_2`, `tetR`, `wecD`, `luxR_1`, `sbp_2` — are worth carrying forward, which is why `consensus()` averages ranks rather than trusting one model.

### Core-genome SNPs in named genes

| XGBoost | Random forest | Extra trees |
|---|---|---|
| ![XGBoost relative importance for SNPs in named genes](docs/known-gene-snps-xgboost.png) | ![Random forest relative importance for SNPs in named genes](docs/known-gene-snps-random-forest.png) | ![Extra trees relative importance for SNPs in named genes](docs/known-gene-snps-extra-trees.png) |

### Core-genome SNPs in hypothetical genes

| XGBoost | Random forest | Extra trees |
|---|---|---|
| ![XGBoost relative importance for SNPs in hypothetical genes](docs/hypothetical-gene-snps-xgboost.png) | ![Random forest relative importance for SNPs in hypothetical genes](docs/hypothetical-gene-snps-random-forest.png) | ![Extra trees relative importance for SNPs in hypothetical genes](docs/hypothetical-gene-snps-extra-trees.png) |

### Core-genome SNPs in unannotated clusters

| XGBoost | Random forest | Extra trees |
|---|---|---|
| ![XGBoost relative importance for SNPs in unannotated clusters](docs/unknown-gene-snps-xgboost.png) | ![Random forest relative importance for SNPs in unannotated clusters](docs/unknown-gene-snps-random-forest.png) | ![Extra trees relative importance for SNPs in unannotated clusters](docs/unknown-gene-snps-extra-trees.png) |

Long ties at identical importance values run down these three SNP panels — many clusters split the isolates the same way, so the ensembles cannot tell them apart. With 51 isolates and a 34/17 class split that is expected: the ranking separates a handful of leading features and then flattens, and the flat tail should not be read as an ordering.

### Classifier benchmark

![Grouped bar chart of accuracy, precision, recall and F1 for XGB, CatBoost, AdaBoost, random forest, extra trees and the stacked model](docs/model-benchmark.png)

Metrics for the six best models on the combined feature set, with a stacked ensemble over an ElasticNet meta-learner. Random forest, extra trees and the stack land together at roughly 94% accuracy and 94% F1; the boosted models sit three to six points lower. Note the y-axis starts at 80%, which stretches a six-point spread across the whole panel.

**Read these numbers as a record of the original run, not as a benchmark.** They come from 51 isolates with feature selection performed on the full matrix, and the stacked model is built from the same probabilities it is scored against. This tool's `evaluate()` scores out-of-fold instead, which is why its numbers on the same kind of data will be lower and more honest.

### SHAP contributions by sequence group

![Grouped bar chart of mean SHAP contribution for seven clusters across three strain groups](docs/shap-group-contributions.png)

The last stage of the notebook fitted a random forest on the seven clusters a genetic
algorithm had selected, explained it with `shap.TreeExplainer`, and averaged the
contributions within three groups of strains: the non-severe isolates, and the severe
isolates split by the sign of their contribution on `group_14_875178_G_*,T`. That split is
what the figure is for — the severe isolates do not form one block. For the majority
(green), `cobS_2_309020_T_C,*` and `group_122_818914_C_T,*` carry nearly all the signal
and `group_14` pushes against severity; for the minority (grey) `group_14` is the largest
positive contributor and `cobS_2` almost drops out. Two routes to the same call.

Two caveats on this panel specifically. The notebook plotted it with Plotly, which stores
no image, so it is redrawn here from the values its cells printed rather than copied from
a saved output. And the red series is the mean contribution toward the *non-severe* class
while the other two are toward *severe*, so the red bars are sign-flipped relative to the
rest; read each series against its own class, not across them. `Shap_Ranker_Class.group_means()`
in this tool reports every group on one class to avoid exactly that.

---

## Interpreting the output

- **Population structure is the standing confounder.** Closely related strains share thousands of clusters, so a model can score well by recognising a lineage that happens to carry the phenotype. Check the top clusters against a phylogeny — Roary's `-e -n` core alignment, via `--align-core`, gives the tree to do it with — before reading any cluster as causal.
- **Presence is not function.** A cluster being called present means Roary clustered a predicted CDS into it, not that the gene is intact, expressed, or regulated the same way.
- **Selection on the full matrix is optimistic.** `train` ranks features over every strain and then cross-validates the models. For a number worth reporting, repeat the selection inside each outer fold.
- **Small cohorts tie.** Below a few dozen strains, many clusters separate the isolates identically; the ranking cannot resolve them, and the tie should be reported rather than broken.
- **These are associations.** The ranking says which clusters a model leaned on, not which genes cause the phenotype.

---

## Project Structure

```text
GWAS_eXML/
├── gwas_exml/
│   ├── __init__.py              # Package exports and version
│   ├── roary_runner.py          # Roary_Runner_Class (Prokka GFFs -> pangenome)
│   ├── pangenome_matrix.py      # Pangenome_Matrix_Class (Roary table -> labelled matrix)
│   ├── feature_selection.py     # Feature_Selector_Class (tree-ensemble rankings)
│   ├── classification.py        # Classifier_Benchmark_Class (out-of-fold scoring, stacking)
│   ├── interpretability.py      # Shap_Ranker_Class (TreeExplainer, per-class contributions)
│   ├── plots.py                 # Figures for each stage
│   └── cli.py                   # Unified CLI (`gwas-exml`)
├── examples/
│   ├── make_synthetic_roary.py  # Roary-shaped test data with a planted association
│   └── run_pipeline.ipynb       # End-to-end walkthrough
├── docs/                        # Figures from the source analysis
├── pyproject.toml               # PEP 621 package and console entry point
├── environment.yml              # Conda environment (Roary + Python stack)
├── requirements.txt             # Analysis-only dependencies
├── LICENSE                      # MIT License
└── README.md
```

---

## License & Citation

Released under the **MIT License**. If you use this pipeline in published research, please also cite the tools it builds on:

- **Roary:** Page et al., *Bioinformatics* (2015) — pangenome construction
- **Prokka:** Seemann, *Bioinformatics* (2014) — annotation, via BactSpadProk
- **SPAdes:** Prjibelski et al., *Current Protocols in Bioinformatics* (2020) — assembly, via BactSpadProk
- **scikit-learn:** Pedregosa et al., *JMLR* (2011)
- **SHAP:** Lundberg & Lee, *NeurIPS* (2017)
