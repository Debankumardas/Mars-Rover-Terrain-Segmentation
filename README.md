 <div align="center">

# MARS ROVER TERRAIN SEGMENTATION

### Pixel-Level Terrain Understanding for Autonomous Planetary Exploration

**Deep Learning • Semantic Segmentation • Space Robotics • Computer Vision**

<br>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NASA AI4Mars](https://img.shields.io/badge/Dataset-NASA%20AI4Mars-0B3D91?style=for-the-badge&logo=nasa&logoColor=white)](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars)
[![Status](https://img.shields.io/badge/Status-In%20Development-orange?style=for-the-badge)]()
[![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey?style=for-the-badge)]()

<br>

<img src="https://assets.science.nasa.gov/dynamicimage/assets/science/psd/photojournal/pia/pia23/pia23897/PIA23897.jpg?fit=clip&h=150&w=150" alt="NASA AI4Mars Curiosity rover terrain reference imagery" width="650">

*Martian terrain observed by the Curiosity rover's Navigation Cameras.*

**Image credit: NASA/JPL-Caltech — [PIA23897](https://science.nasa.gov/photojournal/martian-terrain-as-viewed-in-ai4mars/)**

<br>

</div>

---

## Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Terrain Classes](#-terrain-classes)
- [System Architecture](#-system-architecture)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Model Architectures](#-model-architectures)
- [Expected Segmentation Output](#-expected-segmentation-output)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Evaluation Metrics](#-evaluation-metrics)
- [Experiments and Results](#-experiments-and-results)
- [Challenges and Design Decisions](#-challenges-and-design-decisions)
- [Development Roadmap](#-development-roadmap)
- [Testing and Code Quality](#-testing-and-code-quality)
- [References](#-references)

---

## 01. Project Overview

Mars rover missions require a reliable understanding of surrounding terrain to support safe navigation, scientific exploration and autonomous decision-making.

Unlike conventional image classification, **semantic segmentation assigns a class label to every pixel in an image**, providing a spatial understanding of the environment.

This project aims to develop a deep learning pipeline for segmenting Martian terrain using the **NASA AI4Mars dataset**.

The proposed system will compare two semantic segmentation architectures:

- **U-Net** — a baseline architecture for dense pixel-level prediction.
- **DeepLabV3+** — a more advanced architecture incorporating multi-scale contextual information.

The long-term goal is to investigate how computer vision models can support terrain awareness in planetary exploration.

> **Project Status:** Repository initialization and documentation. Data preparation, model implementation, training and evaluation are pending.

---

## 02. Problem Statement

Autonomous navigation on Mars presents several challenges:

- Irregular and visually ambiguous terrain.
- Variable illumination and shadows.
- Similar textures across different terrain categories.
- Small or partially visible rocks.
- Limited onboard computational resources.
- Potential consequences of incorrect terrain interpretation.

A conventional image classifier produces one label for an entire image. This is insufficient when an image contains multiple terrain types.

Semantic segmentation addresses this limitation by producing a **pixel-level terrain map**.

| Conventional Classification | Semantic Segmentation |
|---|---|
| One label per image | One label per pixel |
| Limited spatial information | Detailed spatial information |
| Identifies dominant content | Separates multiple terrain regions |
| Does not localize boundaries | Estimates terrain boundaries |

**Research question:**

> How effectively can deep learning-based semantic segmentation models identify different Martian terrain categories, and what trade-offs exist between segmentation accuracy and computational cost?

This project investigates terrain perception only. It does not claim to implement a complete autonomous rover navigation or safety-critical obstacle avoidance system.

---

## 03. Project Objectives

### Primary Objectives

- Build a reproducible semantic segmentation pipeline.
- Explore and validate the NASA AI4Mars dataset.
- Implement a U-Net baseline.
- Implement and compare DeepLabV3+.
- Evaluate models using standard segmentation metrics.
- Visualize predicted terrain masks.
- Analyze class-specific model failures.
- Document experiments and computational requirements.

### Technical Deliverables

- [ ] Dataset inspection and validation
- [ ] Image and mask preprocessing pipeline
- [ ] Data augmentation
- [ ] PyTorch dataset and dataloader
- [ ] U-Net baseline
- [ ] DeepLabV3+ implementation
- [ ] Training and validation scripts
- [ ] Evaluation pipeline
- [ ] Segmentation visualization
- [ ] Unit tests
- [ ] Experiment comparison
- [ ] Final technical report

---

## 04. Dataset

<div align="center">

[![NASA AI4Mars](https://img.shields.io/badge/NASA-AI4Mars%20Dataset-0B3D91?style=for-the-badge)](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars)

</div>

### NASA AI4Mars

AI4Mars is a dataset designed to support terrain-aware autonomous driving on Mars through semantic segmentation.

It contains rover imagery and terrain annotations collected through citizen science and expert annotation.

| Property | Description |
|---|---|
| Dataset | AI4Mars |
| Publisher | NASA Jet Propulsion Laboratory |
| Domain | Planetary computer vision |
| Task | Semantic segmentation |
| Data type | Rover images and pixel-level labels |
| Baseline focus | Four terrain categories |
| Training framework | PyTorch |
| Dataset version | To be selected and documented |

### Reference Rover Imagery

<div align="center">

<img src="https://assets.science.nasa.gov/dynamicimage/assets/science/psd/photojournal/pia/pia23/pia23897/PIA23897.jpg?fit=clip&h=150&w=150" width="600" alt="Three Curiosity Navcam terrain examples from NASA AI4Mars">

*Curiosity rover terrain examples used to illustrate the AI4Mars annotation environment.*

*Source: NASA/JPL-Caltech, PIA23897.*

</div>

### Dataset Split Strategy

The proposed dataset will be organized into:

| Split | Purpose |
|---|---|
| Training | Learn model parameters |
| Validation | Tune hyperparameters and select checkpoints |
| Test | Measure final generalization |

The exact split strategy will be determined after inspecting the dataset metadata and official split definitions.

> **Important:** Where possible, related or overlapping rover observations should not be distributed across training and evaluation splits in a way that causes data leakage.

### Dataset Access

- [NASA AI4Mars Open Data](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars)
- [NASA AI4Mars Reference Imagery](https://science.nasa.gov/photojournal/martian-terrain-as-viewed-in-ai4mars/)

The raw dataset is intended to be stored locally rather than committed to the Git repository.

---

## 05. Terrain Classes

The initial project scope will investigate the four commonly used terrain categories from the original AI4Mars terrain segmentation setup.

The exact class identifiers, ignored labels and annotation conventions will be verified against the selected dataset release before implementation.

| Terrain Category | Description | Visual Interpretation |
|---|---|---|
| Soil | Loose or fine-grained surface material | Relatively fine surface texture |
| Bedrock | Exposed consolidated rock surface | Extended rocky surfaces |
| Sand | Fine granular terrain | Potentially smooth or granular regions |
| Big Rock | Larger individual rock formations | Localized rocky objects |

### Conceptual Terrain Label Map

The following colors are proposed visualization colors, not official dataset color identifiers.

<div align="center">

| Visualization | Class |
|:---:|:---|
| 🟤 Brown | Soil |
| 🩶 Gray | Bedrock |
| 🟡 Yellow | Sand |
| 🔴 Red | Big Rock |
| ⚫ Black | Ignored / Unlabeled, if applicable |

</div>

### Why Pixel-Level Labels Matter

A single rover image may contain several terrain categories simultaneously.

The segmentation model should learn to:

1. Identify terrain boundaries.
2. Separate neighboring terrain regions.
3. Recognize small and large rocks.
4. Preserve spatial information.
5. Produce an interpretable terrain map.

Terrain class predictions alone do not establish whether a region is safe or unsafe to traverse. Traversability requires additional information and validation.

---

## 06. System Architecture

The proposed system separates data preparation, model training and inference into distinct components.

```mermaid
flowchart TD
    A["NASA AI4Mars Dataset"] --> B["Dataset Inspection"]
    B --> C["Image and Mask Validation"]
    C --> D["Preprocessing and Label Mapping"]

    D --> E["Training Dataset"]
    D --> F["Validation Dataset"]
    D --> G["Test Dataset"]

    E --> H["Data Augmentation"]
    H --> I["PyTorch DataLoader"]
    F --> I

    I --> J["Model Training"]

    J --> K["U-Net Baseline"]
    J --> L["DeepLabV3+"]

    K --> M["Model Evaluation"]
    L --> M
    G --> M

    M --> N["Quantitative Metrics"]
    M --> O["Qualitative Visualization"]
    M --> P["Computational Benchmark"]

    N --> Q["Model Comparison"]
    O --> Q
    P --> Q

    Q --> R["Best Model Selection"]
    R --> S["Saved Model Checkpoint"]
    S --> T["Inference Pipeline"]
    T --> U["Predicted Terrain Mask"]

    classDef data fill:#264653,stroke:#18323d,color:#ffffff;
    classDef process fill:#1d4ed8,stroke:#173b9b,color:#ffffff;
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#ffffff;
    classDef output fill:#166534,stroke:#14532d,color:#ffffff;

    class A,E,F,G data;
    class B,C,D,H,I,J,M,Q process;
    class K,L model;
    class N,O,P,R,S,T,U output;
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| Data ingestion | Locate and load image-mask pairs |
| Validation | Detect corrupt files and inconsistent labels |
| Preprocessing | Resize, normalize and map labels |
| Augmentation | Improve training data diversity |
| Training | Optimize model parameters |
| Evaluation | Measure segmentation quality |
| Inference | Generate predicted terrain masks |
| Visualization | Compare inputs, labels and predictions |

---

## 07. Machine Learning Pipeline

### End-to-End Workflow

```mermaid
flowchart LR
    A["Input Image"] --> B["Preprocessing"]
    B --> C["Segmentation Model"]
    C --> D["Pixel-Level Logits"]
    D --> E["Argmax"]
    E --> F["Class Mask"]
    F --> G["Color Mapping"]
    G --> H["Terrain Visualization"]

    style A fill:#334155,stroke:#1e293b,color:#ffffff
    style C fill:#7c3aed,stroke:#5b21b6,color:#ffffff
    style F fill:#0369a1,stroke:#075985,color:#ffffff
    style H fill:#166534,stroke:#14532d,color:#ffffff
```

### Training Pipeline

```mermaid
flowchart TD
    A["Image and Ground Truth Mask"] --> B["Batch Preparation"]
    B --> C["Forward Pass"]
    C --> D["Predicted Logits"]
    D --> E["Segmentation Loss"]
    E --> F["Backpropagation"]
    F --> G["Optimizer Update"]
    G --> H["Validation"]
    H --> I{"Improved Model?"}
    I -->|Yes| J["Save Best Checkpoint"]
    I -->|No| K["Continue Training"]
    J --> K
    K --> L{"Training Complete?"}
    L -->|No| B
    L -->|Yes| M["Final Test Evaluation"]
```

### Proposed Preprocessing

- Image loading and integrity checks.
- Mask loading without unintended color conversion.
- Image resizing.
- Nearest-neighbor interpolation for segmentation masks.
- Pixel normalization.
- Dataset-specific label remapping.
- Handling ignored or unlabeled pixels.
- Tensor conversion.

### Proposed Augmentation

- Horizontal flipping, if scientifically appropriate.
- Controlled brightness and contrast variation.
- Random cropping.
- Geometric transformations where justified.
- Image-mask synchronized transformations.

Augmentations will be applied only to training data unless a specific evaluation procedure requires otherwise.

---

## 08. Model Architectures

## Model 01 — U-Net

**Role:** Baseline semantic segmentation architecture.

U-Net uses an encoder-decoder structure with skip connections that combine spatial information from the encoder with features in the decoder.

### Conceptual Architecture

```mermaid
flowchart TD
    A["Input Image"] --> B["Encoder Block 1"]
    B --> C["Encoder Block 2"]
    C --> D["Encoder Block 3"]
    D --> E["Bottleneck"]

    E --> F["Decoder Block 3"]
    F --> G["Decoder Block 2"]
    G --> H["Decoder Block 1"]
    H --> I["Segmentation Head"]
    I --> J["Pixel-Level Prediction"]

    D -.-> F
    C -.-> G
    B -.-> H

    classDef encoder fill:#1d4ed8,stroke:#1e40af,color:#ffffff;
    classDef decoder fill:#0f766e,stroke:#115e59,color:#ffffff;
    classDef core fill:#7c3aed,stroke:#5b21b6,color:#ffffff;

    class B,C,D encoder;
    class F,G,H decoder;
    class E core;
```

### Expected Advantages

- Clear encoder-decoder design.
- Strong baseline for segmentation experiments.
- Skip connections help preserve spatial details.
- Suitable for learning the complete segmentation workflow.

### Potential Limitations

- May struggle with complex multi-scale context.
- Performance depends on encoder capacity and training setup.
- High-resolution inputs can increase memory requirements.

### Proposed Configuration

| Parameter | Initial Plan |
|---|---|
| Architecture | U-Net |
| Encoder | To be selected |
| Input channels | Based on dataset inspection |
| Output channels | Number of selected classes |
| Loss | Cross-entropy baseline |
| Optimizer | AdamW candidate |
| Learning rate | To be tuned |
| Image resolution | To be benchmarked |

---

## Model 02 — DeepLabV3+

**Role:** Advanced comparison model.

DeepLabV3+ incorporates atrous convolution and multi-scale contextual processing to improve semantic segmentation.

Its architecture combines contextual feature extraction with a decoder intended to improve boundary refinement.

### Conceptual Architecture

```mermaid
flowchart TD
    A["Input Image"] --> B["Backbone Feature Extractor"]
    B --> C["High-Level Features"]
    B --> D["Low-Level Features"]

    C --> E["Atrous Spatial Pyramid Pooling"]
    E --> F["Multi-Scale Context Features"]

    F --> G["Upsampling"]
    D --> H["Low-Level Feature Projection"]

    G --> I["Feature Fusion"]
    H --> I

    I --> J["Decoder"]
    J --> K["Upsampling to Input Size"]
    K --> L["Pixel-Level Prediction"]

    classDef backbone fill:#1d4ed8,stroke:#1e40af,color:#ffffff;
    classDef context fill:#7c3aed,stroke:#5b21b6,color:#ffffff;
    classDef decoder fill:#0f766e,stroke:#115e59,color:#ffffff;

    class B,C,D backbone;
    class E,F context;
    class G,H,I,J,K decoder;
```

### Expected Advantages

- Multi-scale feature extraction.
- Improved contextual understanding.
- Potentially better handling of complex terrain boundaries.
- Strong comparison against the U-Net baseline.

### Potential Limitations

- Greater implementation complexity.
- Potentially higher computational requirements.
- More demanding hyperparameter selection.

### Proposed Configuration

| Parameter | Initial Plan |
|---|---|
| Architecture | DeepLabV3+ |
| Backbone | To be selected |
| Context module | ASPP |
| Input channels | Based on dataset inspection |
| Output channels | Number of selected classes |
| Loss | Cross-entropy baseline |
| Optimizer | AdamW candidate |
| Learning rate | To be tuned |

---

## Model Comparison

| Property | U-Net | DeepLabV3+ |
|---|---|---|
| Project role | Baseline | Advanced comparison |
| Architecture | Encoder-decoder | Context-aware encoder-decoder |
| Skip connections | Yes | Low-level feature fusion |
| Multi-scale context | Limited by configuration | ASPP-based |
| Implementation complexity | Lower | Higher |
| Computational cost | To be measured | To be measured |
| mIoU | Not evaluated | Not evaluated |
| Inference latency | Not measured | Not measured |

No architecture will be declared superior until evaluated under a documented and comparable experimental setup.

---

## 09. Expected Segmentation Output

The intended inference pipeline will transform a rover image into a pixel-level terrain prediction.

### Input and Output Relationship

```mermaid
flowchart LR
    A["Original Rover Image"] --> B["Trained Segmentation Model"]
    B --> C["Predicted Class IDs"]
    C --> D["Colorized Segmentation Mask"]
    D --> E["Image and Mask Overlay"]
```

### Planned Visualization Layout

| Panel 1 | Panel 2 | Panel 3 |
|:---:|:---:|:---:|
| Original rover image | Ground truth mask | Predicted mask |
| Model input | Reference labels | Model output |

### Conceptual Output

| Terrain | Proposed Mask Color | Interpretation |
|---|---|---|
| Soil | Brown | Predicted soil region |
| Bedrock | Gray | Predicted bedrock region |
| Sand | Yellow | Predicted sand region |
| Big Rock | Red | Predicted large rock region |
| Ignored pixels | Black | Excluded or unlabeled region, if applicable |

The final visualization will include:

- Original input image.
- Ground truth segmentation mask.
- U-Net prediction.
- DeepLabV3+ prediction.
- Color-coded overlay.
- Per-class legend.
- Optional confidence visualization.

> **Results are not yet available.** This section describes the planned output format. Actual prediction images will be added after training and evaluation.

---

## 10. Technology Stack

### Programming and Deep Learning

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas)](https://pandas.pydata.org/)

</div>

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | Vision utilities and model components |
| segmentation-models-pytorch | Segmentation architectures |
| NumPy | Numerical operations |
| Pandas | Experiment and metadata analysis |
| OpenCV | Image processing |
| Pillow | Image loading |
| Albumentations | Data augmentation |
| Scikit-learn | Supporting data analysis |

### Visualization and Experimentation

| Technology | Purpose |
|---|---|
| Matplotlib | Segmentation visualization |
| Seaborn | Statistical plots |
| Jupyter Notebook | Exploratory analysis |
| tqdm | Progress tracking |
| PyYAML | Configuration management |

### Engineering Tools

<div align="center">

[![Git](https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white)](https://git-scm.com/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github)](https://github.com/)
[![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Ruff](https://img.shields.io/badge/Ruff-Linting-D7FF64?style=flat-square)](https://docs.astral.sh/ruff/)

</div>

| Tool | Purpose |
|---|---|
| Git | Version control |
| GitHub | Repository hosting |
| Pytest | Automated testing |
| Ruff | Linting and code quality |
| PowerShell | Local command-line workflow |
| Cloud GPU | Planned model training |

Dependency versions will be pinned after compatibility testing.

---

## 11. Repository Structure

```text
Mars-Rover-Terrain-Segmentation/
│
├── app/                  # Reserved for future application
│   └── .gitkeep
│
├── configs/              # Reserved for experiment configurations
│   └── .gitkeep
│
├── data/                 # Local data workspace
│   └── .gitkeep
│
├── notebooks/            # Exploratory analysis workspace
│   └── .gitkeep
│
├── reports/              # Reports and future visualizations
│   └── .gitkeep
│
├── src/                  # Future source implementation
│   └── .gitkeep
│
├── tests/                # Future automated tests
│   └── .gitkeep
│
├── .gitignore            # Git exclusion rules
├── README.md             # Project documentation
└── requirements.txt      # Python dependencies
```

This structure reflects the initialized repository. Additional files will be introduced alongside their corresponding implementation stages.

---

## 12. Getting Started

### Prerequisites

- Python 3.12.
- Git.
- PowerShell on Windows.
- Internet connection for dependency and dataset access.
- Sufficient local storage for the selected dataset.
- A cloud GPU or compatible local GPU for larger training experiments.

### Clone the Repository

```powershell
git clone https://github.com/Debankumardas/Mars-Rover-Terrain-Segmentation.git
cd Mars-Rover-Terrain-Segmentation
```

### Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

### Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

After the project dependencies have been validated:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Verify the Environment

```powershell
python --version
python -m pip check
```

### Verify PyTorch

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Hardware Strategy

| Stage | Planned Environment |
|---|---|
| Repository setup | Local CPU |
| Dataset inspection | Local CPU |
| Preprocessing | Local CPU |
| Unit testing | Local CPU |
| Small model experiments | CPU or cloud GPU |
| Full model training | Cloud GPU preferred |
| Inference benchmarking | Documented CPU/GPU environment |

> Training and inference commands will be added when the corresponding scripts are implemented. Do not attempt to run nonexistent training scripts.

---

## 13. Evaluation Metrics

Pixel accuracy alone can be misleading when one terrain class dominates the image.

The project will use multiple evaluation metrics.

### Intersection over Union

Measures the overlap between predicted and ground truth regions for each class.

**IoU = TP / (TP + FP + FN)**

Where:

- TP — True positives.
- FP — False positives.
- FN — False negatives.

### Mean Intersection over Union

The arithmetic mean of IoU across evaluated classes.

**mIoU = Sum of class IoUs / Number of evaluated classes**

### Dice Score

Measures the similarity between predicted and ground truth regions.

**Dice = 2 × TP / (2 × TP + FP + FN)**

### Pixel Accuracy

Measures the proportion of correctly classified evaluated pixels.

**Pixel Accuracy = Correctly classified pixels / Total evaluated pixels**

### Additional Metrics

| Metric | Purpose |
|---|---|
| Per-class IoU | Identify weak terrain categories |
| Mean IoU | Primary model comparison |
| Dice score | Region overlap quality |
| Pixel accuracy | Overall pixel correctness |
| Confusion matrix | Analyze class confusion |
| Inference latency | Measure prediction speed |
| Model parameters | Measure architecture size |
| Peak memory | Estimate computational requirements |

Ignored labels will be excluded consistently from applicable evaluation calculations.

---

## 14. Experiments and Results

### Experiment Tracking

All experiments should document:

- Dataset release and subset.
- Training and validation splits.
- Random seed.
- Architecture and encoder.
- Input resolution.
- Batch size.
- Optimizer and learning rate.
- Number of epochs.
- Loss function.
- Augmentation strategy.
- Hardware environment.
- Training duration.
- Evaluation metrics.

### Planned Experiment Table

| Experiment | Architecture | Resolution | mIoU | Dice | Status |
|---|---|---|---:|---:|---|
| EXP-001 | U-Net | TBD | — | — | Planned |
| EXP-002 | DeepLabV3+ | TBD | — | — | Planned |
| EXP-003 | Best model with augmentation | TBD | — | — | Planned |
| EXP-004 | Hyperparameter tuning | TBD | — | — | Planned |

### Model Performance

| Metric | U-Net | DeepLabV3+ |
|---|---:|---:|
| Mean IoU | — | — |
| Mean Dice | — | — |
| Pixel Accuracy | — | — |
| Soil IoU | — | — |
| Bedrock IoU | — | — |
| Sand IoU | — | — |
| Big Rock IoU | — | — |
| Model Parameters | — | — |
| Inference Latency | — | — |
| Peak Memory | — | — |

**No measured performance is available yet.**

### Planned Visual Results

```text
reports/
└── figures/
    ├── dataset_samples.png
    ├── class_distribution.png
    ├── training_loss.png
    ├── validation_miou.png
    ├── unet_predictions.png
    ├── deeplab_predictions.png
    ├── model_comparison.png
    └── confusion_matrix.png
```

These filenames are planned artifacts and do not currently represent completed results.

### Qualitative Error Analysis

The evaluation will investigate:

- Misclassification between visually similar terrain.
- Missed small rocks.
- Boundary prediction errors.
- Shadow-related confusion.
- Rare-class performance.
- Overconfident incorrect predictions.
- Differences between the two architectures.

---

## 15. Challenges and Design Decisions

### 01. Class Imbalance

Some terrain categories may occupy substantially more pixels than others.

**Planned mitigation:**

- Measure class frequency.
- Report per-class IoU.
- Investigate weighted loss functions.
- Compare alternative sampling strategies.

### 02. Data Leakage

Adjacent rover observations can contain visually similar or overlapping terrain.

**Planned mitigation:**

- Inspect official dataset splits.
- Avoid accidental duplication across splits.
- Document any custom split strategy.
- Preserve an independent final test set.

### 03. Computational Constraints

High-resolution semantic segmentation can be expensive on CPU-only hardware.

**Planned mitigation:**

- Start with smaller input resolutions.
- Benchmark memory usage.
- Use smaller batches where necessary.
- Separate local debugging from full GPU training.

### 04. Mask Integrity

Incorrect resizing or color conversion can introduce invalid class labels.

**Planned mitigation:**

- Validate unique mask values.
- Use nearest-neighbor mask interpolation.
- Check image-mask alignment.
- Add automated preprocessing tests.

### 05. Scientific Validity

Terrain appearance alone may not be sufficient to infer physical traversability.

**Design decision:**

This project focuses on semantic terrain identification rather than claiming operational rover safety or mission-ready navigation.

---

## 16. Development Roadmap

```mermaid
gantt
    title Mars Terrain Segmentation Development Plan
    dateFormat YYYY-MM-DD
    axisFormat %d %b

    section Foundation
    Repository initialization       :done, a1, 2026-01-01, 2d
    Documentation and setup        :active, a2, after a1, 3d

    section Data Engineering
    Dataset acquisition            :a3, after a2, 4d
    Exploratory data analysis      :a4, after a3, 5d
    Preprocessing and validation   :a5, after a4, 5d

    section Modeling
    U-Net implementation           :a6, after a5, 5d
    Baseline training              :a7, after a6, 5d
    DeepLabV3+ implementation      :a8, after a7, 5d
    Comparative experiments        :a9, after a8, 7d

    section Evaluation
    Quantitative evaluation        :a10, after a9, 4d
    Error analysis                 :a11, after a10, 4d
    Inference pipeline             :a12, after a11, 5d

    section Engineering
    Automated testing              :a13, after a12, 4d
    Final documentation            :a14, after a13, 3d
```

*Illustrative roadmap only. Dates do not represent actual completion dates or committed deadlines.*

### Phase 1 — Foundation

- [x] Initialize repository.
- [x] Establish directory structure.
- [x] Configure Git ignore rules.
- [ ] Complete project README.
- [ ] Audit dependencies.
- [ ] Validate Python environment.

### Phase 2 — Data Engineering

- [ ] Select AI4Mars release.
- [ ] Acquire dataset.
- [ ] Inspect image and mask formats.
- [ ] Validate terrain labels.
- [ ] Analyze class distribution.
- [ ] Implement preprocessing.
- [ ] Implement augmentation.

### Phase 3 — Baseline Modeling

- [ ] Implement PyTorch dataset.
- [ ] Implement dataloader.
- [ ] Implement U-Net.
- [ ] Validate forward pass.
- [ ] Train baseline model.
- [ ] Evaluate baseline predictions.

### Phase 4 — Advanced Modeling

- [ ] Implement DeepLabV3+.
- [ ] Configure comparable experiments.
- [ ] Train advanced model.
- [ ] Compare segmentation metrics.
- [ ] Analyze computational trade-offs.

### Phase 5 — Evaluation

- [ ] Evaluate on held-out test data.
- [ ] Generate segmentation visualizations.
- [ ] Analyze per-class performance.
- [ ] Investigate failure cases.
- [ ] Select best checkpoint.

### Phase 6 — Engineering and Documentation

- [ ] Implement inference pipeline.
- [ ] Add automated tests.
- [ ] Add linting checks.
- [ ] Document experiment configurations.
- [ ] Publish actual result figures.
- [ ] Complete final technical report.

---

## 17. Testing and Code Quality

The project will prioritize reproducibility and maintainability alongside model performance.

### Planned Unit Tests

| Test | Purpose |
|---|---|
| Image loading | Validate supported input files |
| Mask loading | Preserve class identifiers |
| Image-mask pairing | Ensure correct correspondence |
| Mask resizing | Preserve valid labels |
| Dataset indexing | Validate dataset behavior |
| Tensor shapes | Confirm expected dimensions |
| Model forward pass | Validate output dimensions |
| Loss computation | Confirm valid gradients and loss |
| Metric calculation | Verify numerical correctness |
| Inference output | Confirm prediction mask format |

### Run Tests

After tests have been implemented:

```powershell
python -m pytest -v
```

### Run Linting

```powershell
ruff check .
```

### Engineering Principles

- Reproducible experiments.
- Modular source code.
- Explicit configuration.
- Automated validation.
- Meaningful Git commits.
- Separation of raw data and source code.
- Honest reporting of measured results.
- Documentation synchronized with implementation.

---

## 18. Future Extensions

Potential extensions after the core project is validated:

- Lightweight segmentation architectures.
- Model quantization.
- ONNX export.
- CPU inference optimization.
- Confidence and uncertainty visualization.
- Interactive segmentation demo.
- Rover-camera domain adaptation.
- Additional planetary terrain datasets.
- Traversability research using suitable additional labels and sensor information.

These are research directions, not implemented capabilities.

---

## 19. References

### Dataset and Mission Resources

1. [NASA — AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars)

2. [NASA/JPL-Caltech — Martian Terrain as Viewed in AI4Mars, PIA23897](https://science.nasa.gov/photojournal/martian-terrain-as-viewed-in-ai4mars/)

3. [NASA — Mars Exploration Program](https://mars.nasa.gov/)

4. [NASA — Curiosity Rover](https://science.nasa.gov/mission/msl-curiosity/)

### Research Papers

5. [AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars](https://arxiv.org/abs/2104.10160)

6. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)

7. [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation — DeepLabV3+](https://arxiv.org/abs/1802.02611)

### Technical Documentation

8. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

9. [Torchvision Documentation](https://docs.pytorch.org/vision/stable/index.html)

10. [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch)

11. [Albumentations](https://albumentations.ai/)

12. [GitHub Mermaid Diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams)

---

## Project Status

<div align="center">

| Stage | Current Status |
|---|:---:|
| Repository Initialization | Complete |
| Project Documentation | In Progress |
| Dependency Validation | Pending |
| Dataset Preparation | Pending |
| U-Net Implementation | Pending |
| DeepLabV3+ Implementation | Pending |
| Model Training | Pending |
| Model Evaluation | Pending |
| Inference Pipeline | Pending |
| Final Results | Pending |

<br>

**MARS ROVER TERRAIN SEGMENTATION**

*Exploring pixel-level terrain perception for planetary robotics.*

<br>

[![GitHub Repository](https://img.shields.io/badge/View%20Repository-GitHub-181717?style=for-the-badge&logo=github)](https://github.com/Debankumardas/Mars-Rover-Terrain-Segmentation)

<br>

<sub>Independent deep learning and computer vision project using publicly available planetary science resources.</sub>

<sub>Not an official NASA project and not affiliated with NASA or JPL.</sub>

</div>
