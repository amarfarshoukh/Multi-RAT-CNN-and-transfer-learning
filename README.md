<div align="center">

# 5G Sentinel V2 — Multi-RAT Wireless Technology Recognition

**Comparative Deep Learning Study: Custom CNN vs. Transfer Learning**

M2 Artificial Intelligence & Data Engineering · Lebanese University  
MIAI 504 — Neural Networks and Deep Learning · 2026

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-CNN-D00000?logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Evaluation-F7931E?logo=scikitlearn&logoColor=white)

**88.75% test accuracy · 88.69% test macro-F1 · 89,957 parameters**

</div>

## Overview

5G Sentinel V2 is an academic deep learning project investigating the recognition of wireless signal categories from radio-frequency (RF) features. It extends the earlier [5G Sentinel project](https://github.com/amarfarshoukh/5G-Sentinel-CNN-and-transfer-learning) from binary image classification to five-class classification using numerical frequency-domain inputs.

The central research question is whether a compact, task-specific convolutional neural network can outperform ImageNet-pretrained architectures on the same RF-derived representation.

The experiments compare a custom CNN with MobileNetV2 and EfficientNetB0 through architecture design, randomized hyperparameter trials, progressive fine-tuning, robustness experiments and held-out evaluation.

## Dataset

The study uses the [Multi-RAT dataset](https://zenodo.org/records/10811147), published by IDLab/Ghent University–imec. The inspected MATLAB/HDF5 file contains the following data:

| Property                           |                 Value |
| ---------------------------------- | --------------------: |
| Source observations                |                92,500 |
| Numerical features per observation |                 1,760 |
| Numeric classes                    |                     5 |
| Source observations per class      |                18,500 |
| Balanced research subset           |                10,000 |
| Selected observations per class    |                 2,000 |
| Training / validation / test       | 5,915 / 2,058 / 2,027 |

The input is interpreted as 880 real and 880 imaginary frequency-domain components in split I/Q order. The class codes are retained as **Class 0–4** because the correspondence between the numeric labels and specific wireless technologies was not established from the available metadata.

## Methodology

```mermaid
flowchart TD
    A["MATLAB / HDF5 dataset"] --> B["Schema inspection & balanced sampling"]
    B --> C["Validity & duplicate checks"]
    C --> D["Source-order-blocked train / validation / test split"]
    D --> E["Training-fitted clipping and scaling"]
    E --> F["Real, imaginary and log-magnitude encoding"]
    F --> G["96 × 96 × 3 feature maps"]
    G --> H["Custom CNN"]
    G --> I["MobileNetV2"]
    G --> J["EfficientNetB0"]
    H --> K["Validation-based model comparison"]
    I --> K
    J --> K
    K --> L["Selected CNN and MobileNetV2: held-out testing"]
```

### 1. RF feature engineering

- Sample the five classes using a reproducible random seed.
- Screen the selected observations for invalid values, constant vectors and exact duplicates.
- Keep source-order blocks of 100 records together during stratified partitioning.
- Fit clipping and normalization statistics exclusively on the training partition.
- Construct three 40 × 22 grids from the real, imaginary and log-magnitude components, then resize to 96 × 96 × 3.

These image-like tensors encode numerical RF features; they are not conventional camera images or physical spectrograms.

### 2. Custom CNN development

- Compare two-block and three-block CNNs, 1D and 2D approaches, and alternative pooling heads.
- Evaluate ReLU and LeakyReLU activation functions.
- Investigate cross-entropy versus focal loss, Adam/AdamW/SGD, learning rates, dropout and Gaussian noise.
- Assess sensitivity to the first frequency coefficient, random initialization and alternative validation partitions.
- Select the best checkpoint using validation macro-F1.

The selected model is a three-block CNN with LeakyReLU and a five-class softmax output.

### 3. Transfer learning

Two ImageNet-pretrained backbones are evaluated using the same encoded inputs:

| Architecture   | Strategies                                                                |
| -------------- | ------------------------------------------------------------------------- |
| MobileNetV2    | Frozen backbone, fine-tuning of 30, 80 and 120 layers, continued training |
| EfficientNetB0 | Frozen backbone, fine-tuning of 80 and 160 layers, continued training     |

The original test partition is reserved for evaluation of the selected custom CNN and the strongest MobileNetV2 configuration.

## Experimental results

### Validation comparison

| Model                                           | Validation macro-F1 | Total parameters |
| ----------------------------------------------- | ------------------: | ---------------: |
| **Custom CNN + LeakyReLU**                      |          **92.02%** |       **89,957** |
| MobileNetV2 — 120-layer fine-tuning             |              84.62% |        2,264,389 |
| EfficientNetB0 — extended 160-layer fine-tuning |              82.13% |        4,055,976 |

### Held-out test comparison

| Metric                          | Custom CNN + LeakyReLU |   MobileNetV2 |
| ------------------------------- | ---------------------: | ------------: |
| Accuracy                        |             **88.75%** |        80.22% |
| Macro-F1                        |             **88.69%** |        80.06% |
| Balanced accuracy               |             **88.72%** |        80.22% |
| Cross-entropy (lower is better) |             **0.3124** |        0.5022 |
| Correct predictions             |      **1,799 / 2,027** | 1,626 / 2,027 |

EfficientNetB0 was compared on validation data only; no held-out test score is reported for that architecture.

**Key finding:** the custom CNN achieved an approximately **8.63 percentage-point advantage in test macro-F1** over the strongest tested transfer-learning model, while using about 25 times fewer parameters than MobileNetV2. This suggests that designing a compact architecture around the RF feature representation was more successful than transferring natural-image features under the tested conditions.

The numbers above are recorded experimental results from the consolidated notebook, not newly executed benchmarks.

## Repository structure

| Path                                                                                                                               | Contents                                                                 |
| ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| [notebooks/01_MultiRAT_Custom_CNN.ipynb](notebooks/01_MultiRAT_Custom_CNN.ipynb)                                                   | Custom CNN experiments                                                   |
| [notebooks/02_MultiRAT_Transfer_Learning_and_Fine_Tuning.ipynb](notebooks/02_MultiRAT_Transfer_Learning_and_Fine_Tuning.ipynb)     | Transfer-learning and fine-tuning experiments                            |
| [notebooks/5G_Sentinel_MultiRAT_Final_Notebook_Presentable.ipynb](notebooks/5G_Sentinel_MultiRAT_Final_Notebook_Presentable.ipynb) | Consolidated methodology, recorded outputs and final evaluation          |
| [notebooks/](notebooks/)                                                                                                           | Additional notebook versions, submission notebooks and Colab experiments |
| [results/MultiRAT_Results/](results/MultiRAT_Results/)                                                                             | Experiment artifacts and results                                         |

## Reproducing the experiments

Python 3.10 was used for the recorded consolidated study. Its main dependencies include TensorFlow/Keras, NumPy, pandas, SciPy, h5py, scikit-learn, Matplotlib and Pillow.

1. Clone the repository:

   ```bash
   git clone https://github.com/amarfarshoukh/Multi-RAT-CNN-and-transfer-learning.git
   cd Multi-RAT-CNN-and-transfer-learning
   ```

2. Create a Python environment and install the notebook dependencies:

   ```bash
   python -m pip install jupyter tensorflow numpy pandas scipy h5py scikit-learn matplotlib pillow
   ```

3. Obtain the dataset from the original [Zenodo record](https://zenodo.org/records/10811147), extract the MATLAB file, and locate it at:

   ```text
   data/raw/dataset_multirat/dataset_noise_added.mat
   ```

4. Start Jupyter from the notebook directory:

   ```bash
   cd notebooks
   jupyter notebook
   ```

5. Open the consolidated notebook to review the recorded analysis, or the two experiment notebooks to explore the CNN and transfer-learning stages. Adjust the dataset path for your environment as needed. Full retraining requires sufficient compute, and evaluation of saved checkpoints requires the corresponding model files.

## Limitations and future work

- The reported study uses a balanced subset, rather than all 92,500 source observations.
- Numeric-to-technology label mapping requires confirmation from an authoritative codebook.
- Source-order partitions prevent overlap between constructed blocks, but cannot establish independence between actual recording sessions.
- The project has not established live deployment performance, inference latency or robustness across independent RF captures.

Future experiments could train on the complete dataset, use verified recording-session groups, test independent signal captures and explore RF-pretrained models.

## References

- Girmay, M. (2024). [Dataset: IQ Samples of LTE, 5G NR, Wi-Fi, ITS-G5, and C-V2X PC5](https://doi.org/10.5281/zenodo.10811147). Zenodo.
- Girmay et al. (2023). [Technology recognition and traffic characterization for wireless technologies in ITS band](https://doi.org/10.1016/j.vehcom.2022.100563). Vehicular Communications.
- Sandler et al. (2018). [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://doi.org/10.1109/CVPR.2018.00474). CVPR.
- Tan & Le (2019). [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://proceedings.mlr.press/v97/tan19a.html). ICML.

---

## Project Team

- Amar Masalkhi Farshoukh
- Aya Mrad
- Zahraa Tarhini

**Academic Program:** M2 – Artificial Intelligence & Data Engineering  
**Institution:** Lebanese University – Faculty of Science  
**Course:** MIAI 504 – Neural Networks and Deep Learning  
**Academic Year:** 2026–2027
