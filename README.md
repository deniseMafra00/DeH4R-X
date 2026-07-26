# DeH4R-X
Density-based specialization of DeH4R for road network extraction from high-resolution aerial imagery. Implements hard routing across specialized expert models (rural, suburban, and urban), evaluated on the RSEB dataset. Master's thesis — PPGC/UFRGS
# DeH4R-X

**Density-specialized extension of [DeH4R](https://github.com/godx-7/DeH4R) for road network graph extraction from high-resolution aerial imagery.**

DeH4R-X extends the original DeH4R implementation with a **road-density-based expert strategy**. The suffix **X** identifies this expert-based extension. A ConvNeXt-Tiny classifier assigns each `512 × 512` image patch to one of three density classes: **rural**, **suburban**, or **urban**.

Only two road-extraction experts are trained:

- a **suburban expert**, trained with suburban patches;
- an **urban expert**, trained with urban patches.

Patches classified as **rural** bypass the DeH4R extraction model and receive an **empty graph**, because this class represents patches without mapped roads under the density definition adopted in this work.

The method is evaluated on the **RSEB dataset**, composed of `2048 × 2048` aerial-image tiles at `1 m/pixel`, subdivided into `512 × 512` patches for classification, training, and inference.

This repository is part of a master's thesis developed at the Graduate Program in Computing (PPGC), Institute of Informatics, Federal University of Rio Grande do Sul (UFRGS). It builds on the official DeH4R implementation by Gong and Ji (2026); see [Credits](#credits).

---

## Motivation

Road-network structure varies substantially across territorial contexts. Sparse or road-free regions, suburban layouts, and dense urban networks present different geometric and topological patterns. A single generalist model must represent all these conditions with one set of parameters.

DeH4R-X investigates whether separating the learning process by road density improves road-network extraction. The proposed approach is inspired by a Mixture-of-Experts rationale, but uses a **separately trained classifier and deterministic hard routing**, rather than a jointly learned gating network.

---

## Expert pipeline

The DeH4R-X pipeline follows the sequence below.

### Stage 1 — Prepare the RSEB dataset

The original RSEB tiles are organized in the format expected by DeH4R. Each tile has:

- RGB image;
- reference road graph;
- road mask;
- keypoint mask;
- sample-point mask;
- train, validation, or test assignment.

The full tiles have size `2048 × 2048`, while DeH4R processes `512 × 512` patches.

### Stage 2 — Generate density labels for 512 × 512 patches

Training and validation tiles are divided into `512 × 512` patches. The road occupancy of each patch is calculated from the reference data and converted into one of three labels:

- **rural**: no mapped road pixels;
- **suburban**: road occupancy above zero and below the urban threshold;
- **urban**: road occupancy equal to or above the adopted threshold.

For the `512 × 512` experiments, the urban threshold used in the thesis is **1% road occupancy**.

The resulting patch identifiers and labels are stored in JSON or patch-list files. These files are used both to train the classifier and to define the samples available to each DeH4R specialist.

### Stage 3 — Train the density classifier

A **ConvNeXt-Tiny** classifier is trained to predict the three density classes from RGB patches:

```text
rural | suburban | urban
```

The classifier learns visual similarity to the density classes. It does not directly detect roads or reconstruct the road graph.

### Stage 4 — Classify patches and save routed patch lists

After training, the classifier is applied offline to the RSEB patches. For each patch, the predicted class is saved.

These predictions are converted into class-specific patch lists, for example:

```text
density_patchlists/
├── train_suburban.json
├── train_urban.json
├── valid_suburban.json
├── valid_urban.json
└── test_predictions.json
```

The exact filenames may differ in the local experiment directory. Rural patches do not form a third DeH4R training set because no rural extraction expert is trained.

### Stage 5 — Train the suburban expert

The suburban DeH4R model is trained only with patches assigned to the suburban training subset.

Conceptually:

```bash
python train.py \
  --config config/custom/rseb_suburban_sam2.yml \
  --n_gpus 1 \
  --output_dir runs/deh4r_suburban \
  --wandb_mode disabled
```

### Stage 6 — Train the urban expert

The urban DeH4R model is trained only with patches assigned to the urban training subset.

Conceptually:

```bash
python train.py \
  --config config/custom/rseb_urban_sam2.yml \
  --n_gpus 1 \
  --output_dir runs/deh4r_urban \
  --wandb_mode disabled
```

The configuration files must point to the corresponding density-specific patch lists. Replace the example filenames above with the filenames present in the experiment directory.

### Stage 7 — Run routed inference

During routed inference, each `2048 × 2048` test tile is processed patch by patch:

1. split the tile into `512 × 512` patches;
2. classify each patch with ConvNeXt-Tiny;
3. apply the routing rule:
   - **rural** → empty graph;
   - **suburban** → suburban DeH4R checkpoint;
   - **urban** → urban DeH4R checkpoint;
4. transform the patch predictions back to tile coordinates;
5. merge the patch-level outputs;
6. save the reconstructed graph and auxiliary predictions for the complete tile.

The routing is therefore performed **before road-graph extraction for each patch**, while graph merging occurs only after all patch predictions have been returned to the coordinate system of the original tile.

### Stage 8 — Evaluate the complete tile graphs

Metrics are calculated on the reconstructed `2048 × 2048` tile outputs, rather than independently on isolated patches.

Conceptually:

```bash
bash ./scripts/run_metrics_rseb.sh /path/to/inference/output
```

The evaluation output can then be aggregated per tile using macro-averaging, assigning equal weight to each test tile.

---

## Pipeline overview

```text
RSEB tiles and reference graphs
              |
              v
Generate masks and 512 × 512 patch metadata
              |
              v
Calculate density labels using reference road occupancy
              |
              v
Train ConvNeXt-Tiny density classifier
              |
              v
Classify patches and save predicted class lists
              |
      +-------+--------+
      |                |
      v                v
Suburban patches    Urban patches
      |                |
      v                v
Train suburban      Train urban
DeH4R expert        DeH4R expert
      |                |
      +-------+--------+
              |
              v
Routed inference on test patches
 rural -> empty graph
 suburban -> suburban expert
 urban -> urban expert
              |
              v
Merge patch graphs into complete tiles
              |
              v
APLS and TOPO evaluation
```

---

## Repository structure

This package contains the DeH4R code adapted to accept a custom dataset. The currently available structure is:

```text
DeH4R-main/
├── GTE_graph_utils/             # graph decoding and simplification utilities
├── config/
│   ├── cityscale/               # original CityScale configurations
│   └── custom/                  # custom-dataset configurations
├── metrics_cityscale/           # APLS, TOPO and pixel metric implementations
├── sam/                         # SAM implementation inherited from DeH4R
├── sam2/                        # SAM2 implementation inherited from DeH4R
├── scripts/                     # original training, inference and metric scripts
├── criterion.py
├── data_preprocess.py           # mask generation for custom datasets
├── dataset.py                   # dataset and patch sampling
├── infer.py                     # DeH4R inference
├── label_generator.py
├── matcher.py
├── model.py
├── train.py                     # DeH4R training
├── utils.py
├── README.md
└── README_CUSTOM_DATASET.md
```

The density classifier, patch-list generation, and routed-inference scripts used in the thesis may be maintained outside this base package. They should not be listed as repository folders unless they are actually included in the published repository.

---

## Environment setup

Install the environment required by DeH4R and activate it before preprocessing, training, or inference.

The custom package supports a configurable dataset through YAML files under `config/custom/`.

Example:

```bash
python train.py \
  --config config/custom/template_custom.yml \
  --n_gpus 1 \
  --output_dir runs/custom \
  --wandb_mode disabled
```

The thesis experiments used NVIDIA Tesla V100 GPUs with 32 GB of memory.

---

## Data organization

A custom RSEB configuration follows the structure below:

```text
data/RSEB/
├── data_split_exp_full.json
├── dataset_RSEB/
│   ├── images/
│   ├── graphs/
│   ├── keypoint_mask/
│   ├── samplepoint_mask/
│   └── road_mask/
└── density_patchlists/
```

The paths must be matched to the actual server organization in the YAML configuration. The custom DeH4R loader expects image, graph, and mask patterns plus a split JSON.

Example fields:

```yaml
DATASET: custom
IMAGE_SIZE: 2048
PATCH_SIZE: 512

DATA:
  SPLIT_JSON: /path/to/data_split_exp_full.json
  RGB_PATTERN: /path/to/images/{id}.png
  KEYPOINT_MASK_PATTERN: /path/to/keypoint_mask/{id}.png
  SAMPLEPOINT_MASK_PATTERN: /path/to/samplepoint_mask/{id}.png
  ROAD_MASK_PATTERN: /path/to/road_mask/{id}.png
  GRAPH_PATTERN: /path/to/graphs/{id}.p
```

---

## Generate DeH4R masks

When only RGB images and reference graphs are available, generate the masks required by DeH4R:

```bash
python data_preprocess.py --config config/custom/template_custom.yml
```

This step generates the keypoint, sample-point, and road masks at the paths specified in the YAML file.

---

## Important implementation notes

- The density classifier has **three output classes**, but DeH4R-X uses only **two DeH4R extraction experts**.
- Rural patches are not sent to an extraction network; they produce an empty graph.
- Density labels used to organize training samples are derived from reference road occupancy.
- At inference time, routing uses the classifier prediction, not the reference density label.
- The classifier and the DeH4R experts are trained separately.
- This is hard routing: each patch is assigned to exactly one route.
- Complete-tile outputs are reconstructed after patch-level inference.
- DeH4R graph-building parameters such as `DECODE` and `TRACE` remain controlled by the YAML configuration.

---

## Related repositories

Related expert-based extensions developed in the same research project include:

- **RNGDet++-X** — specialization at the `128 × 128` ROI level;
- **SAM-Road-X** — specialization at the `512 × 512` patch level;
- **DeH4R-X** — specialization at the `512 × 512` patch level with rural bypass and two extraction experts.

---

## Credits

This work is derived from the official DeH4R implementation:

> Gong, D.; Ji, S. **DeH4R: A Decoupled and Hybrid Method for Road Network Graph Extraction.** IEEE Transactions on Geoscience and Remote Sensing, v. 64, p. 1–11, 2026. DOI: 10.1109/TGRS.2026.3679934.

Original code: <https://github.com/godx-7/DeH4R>

DeH4R builds on concepts and components from SAM-Road, Sat2Graph, RNGDet++, DETR, SAM, and SAM2. Users must respect the licenses and attribution requirements of the original projects.

---

## Citation

When using this code, cite both the thesis and the original DeH4R paper.

### Thesis

```bibtex
@mastersthesis{mafra2026road,
  author  = {Denise Mafra},
  title   = {Extração de Redes Viárias a Partir de Imagens Aéreas: Uma Abordagem com Modelos Especializados em Densidade Urbana e Inferência Iterativa Baseada em Grafos},
  school  = {Universidade Federal do Rio Grande do Sul, Programa de Pós-Graduação em Computação},
  year    = {2026},
  address = {Porto Alegre, Brasil}
}
```

### DeH4R

```bibtex
@article{gong2026deh4r,
  author  = {Gong, Dengxian and Ji, Shunping},
  title   = {DeH4R: A Decoupled and Hybrid Method for Road Network Graph Extraction},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  volume  = {64},
  pages   = {1--11},
  doi     = {10.1109/TGRS.2026.3679934}
}
```

---

## License and data availability

This repository is derived from DeH4R, so any redistributed code must remain compatible with the license of the original implementation.

The RSEB imagery, labels, trained checkpoints, and density patch lists may be subject to institutional data-sharing restrictions. Confirm the publication and redistribution policy before making these assets publicly available.

---

## Acknowledgments

Developed at PPGC/UFRGS under the supervision of Prof. Dr. Claudio Rosito Jung, with Prof. Dr. Anderson Rocha Tavares as co-supervisor.
