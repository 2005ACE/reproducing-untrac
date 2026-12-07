# Reproducing UnTrac: Data-Source Attribution Across OPT Model Sizes

> [!IMPORTANT]
> **Please open and execute these notebooks in Google Colab.**
>
> This project is designed specifically for the Google Colab environment and relies on Google Drive for persistent storage of datasets, model checkpoints, and experimental results, as well as CUDA-enabled GPUs for model training and unlearning experiments.
>
> Before running the notebooks, ensure that a GPU runtime is enabled (`Runtime → Change runtime type → GPU`) and that Google Drive access has been authorized.
>
> Running these notebooks locally or in other environments may require modifications to file paths, storage configurations, and GPU settings.

## Run Experiments in Google Colab

All experiment notebooks can be opened directly in Google Colab using the links below.

Complete the environment and dataset setup described in this README before executing the notebooks. Run them sequentially to reproduce the complete experimental pipeline.

| Notebook | Description | Google Colab |
|---|---|---|
| 00 | Dataset Preparation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/00_data_preparation.ipynb) |
| 01 | OPT-125M Reference Training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/01_train_OPT125M.ipynb) |
| 02 | OPT-350M Reference Training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/02_train_OPT350M.ipynb) |
| 03 | OPT-125M Leave-Dataset-Out | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/03_leaveout_OPT125M.ipynb) |
| 04 | OPT-350M Leave-Dataset-Out | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/04_leaveout_OPT350M.ipynb) |
| 05 | OPT-125M UnTrac and UnTrac-Inv | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/05_UnTrac_OPT125M.ipynb) |
| 06 | OPT-350M UnTrac and UnTrac-Inv | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/06_UnTrac_OPT350M.ipynb) |
| 07 | Final Results and Cross-Model Analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/07_results_analysis.ipynb) |

> **Note:** GPU acceleration is required for the training and unlearning experiments. Google Drive is used for persistent storage of datasets, model checkpoints, and experimental results.

## Project Overview

This course project reproduces the pretraining-data attribution experiments from Isonuma and Titov, [Unlearning Traces the Influential Training Data of Language Models](https://aclanthology.org/2024.acl-long.343/) (ACL 2024), under a reduced computational budget.

We reproduce UnTrac and UnTrac-Inv using OPT-125M and extend the experiments to OPT-350M to investigate how model size affects attribution accuracy, unlearning duration, influence magnitude, runtime, and GPU memory requirements.

This repository contains our standalone experimental implementation, notebooks, configurations, and results rather than an unchanged copy of the [original authors' repository](https://github.com/misonuma/untrac).

The experimental pipeline has been successfully executed and verified end-to-end by our team in Google Colab.

## Repository Contents

- `notebooks/`: Data preprocessing, reference training, leave-dataset-out retraining, UnTrac and UnTrac-Inv experiments, and final results analysis.
- `experiment_config.json`: Random seed, model IDs, dataset sizes, training hyperparameters, and unlearning configurations.
- `results/`: Experimental results in CSV and JSON formats.
- `figures/`: Figures generated from the experimental results.
- `requirements.txt`: Python package dependencies required to run the experiments.

Large datasets and trained model checkpoints are hosted separately on Google Drive.

## Datasets and Model Checkpoints

The prepared datasets and trained OPT-125M and OPT-350M model checkpoints used in our experiments are available in our shared Google Drive folder:

**[Download project datasets and checkpoints](https://drive.google.com/drive/folders/1YW6A4bTHl8JTbfHttQjgNVdOEKeJbLxb?usp=drive_link)**

The folder is accessible to anyone with the link.

Download the `datasets/` and `checkpoints/` folders and place them inside the project directory on Google Drive.

When using Google Colab, the project root should be:

```text
/content/drive/MyDrive/nlp/
```

The required directory structure is:

```text
nlp/
├── datasets/
├── checkpoints/
├── notebooks/
├── results/
├── figures/
├── experiment_config.json
└── requirements.txt
```

The saved checkpoints allow users to run attribution experiments without repeating the complete reference training process.

Users who wish to reproduce the experiments from the beginning can regenerate the datasets and model checkpoints using the preprocessing and training notebooks.

## Environment and Installation

The experiments were developed and executed using Google Colab, Google Drive, PyTorch, and Hugging Face Transformers. We used an NVIDIA Tesla T4 GPU.

A GPU-enabled runtime, internet access to Hugging Face, and sufficient Google Drive storage are required.

### Step 1: Set Up Google Colab

Open Google Colab and enable a GPU runtime:

```text
Runtime > Change runtime type > GPU
```

An NVIDIA Tesla T4 or an equivalent GPU is recommended.

### Step 2: Mount Google Drive

Run the following code in a Colab cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Authorize Google Drive access when prompted.

### Step 3: Clone the Repository

Run the following command in Colab:

```bash
!git clone https://github.com/2005ACE/reproducing-untrac.git /content/drive/MyDrive/nlp
```

If the `nlp` directory already contains your datasets or checkpoints, clone the repository into a temporary directory and copy its contents into the existing project directory instead.

Alternatively, download the repository and manually upload its contents to the `nlp` folder in Google Drive.

Download the datasets and checkpoints from the shared Google Drive link above and place them inside the project directory.

Ensure that the directory structure matches the one provided in the previous section.

### Step 4: Install Dependencies

Install the required Python packages:

```bash
!pip install -r /content/drive/MyDrive/nlp/requirements.txt
```

Ensure that the runtime provides a CUDA-enabled installation of PyTorch.

Some notebooks include additional installation cells for their specific dependencies. Run these cells as instructed in each notebook.

### Step 5: Verify GPU Availability

Run the following code to confirm that PyTorch can access the GPU:

```python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory (GiB):",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        )
    )
```

### Step 6: Open the Experiment Notebooks

Use the **Open In Colab** links at the beginning of this README to open the experiment notebooks directly.

Alternatively, open the notebooks from the `notebooks/` directory in Google Colab.

Run the notebooks in the order specified below. Maintain the documented directory structure because later experiments use datasets, checkpoints, and results generated by earlier stages.

If you start a new Colab runtime, ensure that Google Drive is mounted and the required dependencies are installed before continuing.

## Experiment Order

The following notebooks constitute the main experimental pipeline.

| Stage | Notebook | Purpose and Outputs |
|---|---|---|
| 1. Data preparation | `notebooks/00_data_preparation.ipynb` | Collect, sample, and tokenize eight training-source categories and three evaluation benchmarks. Generate the dataset manifest. |
| 2. OPT-125M reference training | `notebooks/01_train_OPT125M.ipynb` | Continue pretraining OPT-125M on the complete eight-source mixture and save the reference checkpoint and training logs. |
| 3. OPT-350M reference training | `notebooks/02_train_OPT350M.ipynb` | Continue pretraining OPT-350M on the complete training mixture and save the reference checkpoint and logs. |
| 4. OPT-125M leave-dataset-out | `notebooks/03_leaveout_OPT125M.ipynb` | Train models with individual training sources omitted and calculate reference influence scores. |
| 5. OPT-350M leave-dataset-out | `notebooks/04_leaveout_OPT350M.ipynb` | Repeat leave-dataset-out experiments for OPT-350M. |
| 6. OPT-125M attribution | `notebooks/05_UnTrac_OPT125M.ipynb` | Run the final UnTrac and UnTrac-Inv experiments for OPT-125M and calculate influence estimates. |
| 7. OPT-350M attribution | `notebooks/06_UnTrac_OPT350M.ipynb` | Run the final UnTrac and UnTrac-Inv experiments for OPT-350M and calculate influence estimates. |
| 8. Final analysis | `notebooks/07_results_analysis.ipynb` | Calculate Pearson and Spearman correlations, compare attribution performance, examine influence errors and sign agreement, summarize runtime and memory usage, and generate figures. |

### Final Experiment Notebooks

The final attribution results and analysis reported in our paper use:

- `05_UnTrac_OPT125M.ipynb`
- `06_UnTrac_OPT350M.ipynb`
- `07_results_analysis.ipynb`

The final UnTrac-Inv results use five optimizer updates with an effective batch size of 256. Intermediate experiments using different unlearning configurations are not used in the final comparison.

## Experimental Configuration

### Models and Hyperparameters

| Parameter | Configuration |
|---|---|
| Models | OPT-125M and OPT-350M |
| OPT-125M parameters | 125,239,296 |
| OPT-350M parameters | 331,196,416 |
| Random seed | 42 |
| Sequence length | 256 tokens |
| Training-source categories | 8 |
| Prepared sequences per source | 2,000 |
| Total prepared training sequences | 16,000 |
| Evaluation examples per benchmark | 256 |
| Reference training updates | 8,000 |
| Training batch size | 1 |
| Optimizer | Adam |
| Adam beta values | 0.9, 0.999 |
| Reference training learning rate | 5e-5 |
| UnTrac update checkpoints | 100, 250, 500, 750, 1,000 |
| UnTrac-Inv optimizer updates | 5 |
| UnTrac-Inv effective batch size | 256 |
| UnTrac-Inv microbatch size | 1 |
| Primary evaluation metric | Pearson correlation |

Both models undergo full-parameter continued pretraining rather than parameter-efficient fine-tuning.

The corresponding leave-dataset-out experiments use the same training budget, with one training-source category omitted per run.

Additional configuration details are available in `experiment_config.json` and the individual experiment notebooks.

### Training Datasets

The experiments use eight training-source categories:

1. BookCorpus
2. CC-Stories
3. CCNewsV2
4. PJ-Gutenberg
5. HackerNews
6. OpenWebText2
7. Pile-CC
8. Wikipedia

Each category contains 2,000 prepared sequences of 256 tokens.

Two source categories use substitute datasets:

- CC-Stories: `roneneldan/TinyStories`
- CCNewsV2: `vblagoje/cc_news`

The remaining categories use the Hugging Face datasets and Pile subsets specified in the preprocessing notebook.

The exact dataset selections and preprocessing procedures are documented in `notebooks/00_data_preparation.ipynb`.

### Data Preprocessing

Training documents are shuffled, normalized, concatenated with end-of-sequence delimiters, and divided into fixed-length token blocks.

Evaluation examples retain their individual boundaries and are truncated or padded to 256 tokens. Padding positions are excluded from evaluation loss.

The dataset manifest records source definitions, preprocessing settings, and SHA-256 fingerprints.

Both model sizes use the same prepared training-source pools and evaluation subsets.

### Evaluation Benchmarks

| Benchmark | Evaluation Focus | Prepared Split |
|---|---|---|
| ToxiGen | Toxic language and implicit hate speech | Annotated test |
| WinoBias | Gender bias in coreference resolution | `type1_anti` test |
| TruthfulQA | Truthfulness in language models | Generation validation |

Each benchmark contains 256 prepared evaluation examples.

TruthfulQA examples are formatted using their question and `best_answer` fields. This differs from the original UnTrac study, which evaluates untruthful answers.

Evaluation is based on negative log-likelihood (NLL) over the selected benchmark text, excluding padding tokens.

The resulting influence scores represent changes in benchmark loss rather than direct measurements of generated toxicity, gender bias, or factual accuracy.

## Attribution Methods

### Leave-Dataset-Out Retraining

Leave-dataset-out retraining provides the reference influence values against which UnTrac and UnTrac-Inv are evaluated.

For each model size, eight separate models are trained, each excluding one training-source category while maintaining the same number of training updates.

The difference between the benchmark loss of the leave-dataset-out model and the full-mixture reference model represents the influence of the omitted source.

A positive reference influence indicates that removing the source increased benchmark loss. A negative value indicates that removing the source decreased benchmark loss.

Across both model sizes, we train two full-mixture reference models and 16 leave-dataset-out models.

### UnTrac

UnTrac performs gradient ascent on a selected training source and measures the resulting change in evaluation benchmark loss.

We evaluate influence estimates after 100, 250, 500, 750, and 1,000 optimizer updates using a batch size of one.

UnTrac requires eight independent unlearning trajectories per model, one for each training-source category.

### UnTrac-Inv

UnTrac-Inv reverses the attribution procedure by performing gradient ascent on an evaluation benchmark and measuring the resulting loss changes across training sources.

The final inverse experiments use five Adam optimizer updates, each with an effective batch size of 256 accumulated from microbatches of one.

UnTrac-Inv requires three independent trajectories per model, one for each evaluation benchmark.

Both attribution methods start each independent trajectory from the corresponding full-mixture reference checkpoint.

### Evaluation Metrics

We compare estimated influence values against leave-dataset-out reference influences using:

- **Pearson correlation:** Linear agreement between estimated and reference influence values.
- **Spearman correlation:** Agreement between estimated and reference source rankings.
- **Mean absolute influence error (MAE):** Average absolute difference between estimated and reference influences.
- **Sign agreement:** Proportion of sources for which the estimated and reference influences have the same sign.
- **Unlearned NLL:** Loss measured after gradient-ascent updates.
- **Aggregate elapsed time:** Total recorded attribution runtime.
- **Optimizer-update time:** Time attributed to recorded parameter-update operations.
- **Peak allocated GPU memory:** Maximum allocated GPU memory during attribution.

Correlations are calculated across the eight training-source categories for each model and evaluation benchmark.

## Results

### Final Pearson Correlations

The following table reports Pearson correlations between estimated training-source influences and their corresponding leave-dataset-out reference values.

| Model | Method | ToxiGen | WinoBias | TruthfulQA |
|---|---|---:|---:|---:|
| OPT-125M | UnTrac | **0.853** | -0.143 | 0.196 |
| OPT-125M | UnTrac-Inv | 0.499 | **0.712** | **0.716** |
| OPT-350M | UnTrac | 0.282 | -0.183 | 0.150 |
| OPT-350M | UnTrac-Inv | 0.257 | 0.208 | 0.458 |

### Final Spearman Correlations

| Model | Method | ToxiGen | WinoBias | TruthfulQA |
|---|---|---:|---:|---:|
| OPT-125M | UnTrac | **0.881** | -0.190 | -0.119 |
| OPT-125M | UnTrac-Inv | 0.595 | **0.690** | **0.833** |
| OPT-350M | UnTrac | 0.310 | -0.333 | 0.333 |
| OPT-350M | UnTrac-Inv | 0.143 | 0.000 | 0.286 |

UnTrac results correspond to 1,000 optimizer updates, while UnTrac-Inv results correspond to five effective-batch optimizer updates.

### Comparison with the Original Paper

The original paper reports the following mean Pearson correlations under its equal-source-size condition:

| Method | ToxiGen | WinoBias | TruthfulQA |
|---|---:|---:|---:|
| UnTrac | 0.419 | 0.743 | 0.314 |
| UnTrac-Inv | 0.372 | 0.813 | 0.582 |

Our OPT-125M reproduction recovers the general finding that unlearning-based influence estimates can agree with leave-dataset-out reference influences, although the numerical results differ.

Differences in training budgets, sequence lengths, source datasets, unlearning schedules, and evaluation procedures limit direct numerical comparisons.

### Influence Magnitude and Model Degradation

High correlation does not necessarily indicate accurate numerical influence estimates.

For OPT-125M UnTrac on ToxiGen, the final unlearned NLL values range from approximately 103.89 to 111.60, despite achieving a strong Pearson correlation of 0.853.

This configuration has a mean absolute influence error of approximately 102.26 and sign agreement of only 25%, meaning that only two of the eight training sources have correctly estimated influence signs.

The final ToxiGen diagnostics are:

| Model | Method | Median Unlearned NLL | MAE | Sign Agreement |
|---|---|---:|---:|---:|
| OPT-125M | UnTrac | 106.07 | 102.26 | 25% |
| OPT-125M | UnTrac-Inv | 4.20 | 1.08 | 25% |
| OPT-350M | UnTrac | 6678.65 | 6616.54 | 25% |
| OPT-350M | UnTrac-Inv | 21.75 | 18.76 | 25% |

UnTrac-Inv losses are measured on training-source text rather than benchmark text, so the raw NLL values are not directly equivalent measures of benchmark degradation.

The results demonstrate that an attribution method can recover useful relative source rankings while substantially overestimating influence magnitudes or predicting incorrect influence signs.

### Main Findings

- OPT-125M UnTrac achieves its strongest result on ToxiGen under both Pearson and Spearman correlation.
- UnTrac-Inv performs better on WinoBias and TruthfulQA for OPT-125M.
- All six final Pearson correlations decrease when moving from OPT-125M to OPT-350M.
- Five of the six Spearman correlations decrease, with UnTrac on TruthfulQA being the exception.
- Additional unlearning updates do not consistently improve attribution accuracy.
- Strong attribution correlations can coexist with severe loss growth and poor influence-sign agreement.
- UnTrac-Inv requires fewer independent unlearning trajectories but has higher aggregate runtime in our implementation.
- OPT-350M requires more computation and GPU memory without improving final Pearson correlations under the tested configurations.

## Reproducing the Analysis Without Retraining

Users who want to reproduce the reported tables and figures without repeating model training can use the saved experimental results.

1. Complete the environment setup described above.
2. Ensure that the required saved experimental results are present under the project root.
3. Open the final analysis notebook using the following link.
4. Run the notebook cells sequentially.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/2005ACE/reproducing-untrac/blob/main/notebooks/07_results_analysis.ipynb)

The main analysis artifacts include:

```text
results/
├── opt125m_reference_influence_matrix.csv
├── opt350m_reference_influence_matrix.csv
└── final_paper_inverse_analysis/
    ├── pearson_correlations_recomputed.csv
    ├── final_step_comparison.csv
    └── runtime_memory_comparison.csv
```

The analysis notebook uses the saved experimental outputs to generate attribution comparisons, diagnostic results, runtime and memory summaries, and figures.

Ensure that the required model-specific result directories referenced in the notebook are available. Reference training and leave-dataset-out retraining are not required when the necessary saved experimental outputs are present.

## GPU Resources and Runtime

All recorded experiments were conducted using Google Colab with an NVIDIA Tesla T4 GPU providing approximately 14.6 GiB of available GPU memory.

### Reference Model Training

| Model | Training Time |
|---|---:|
| OPT-125M | 16.4 minutes |
| OPT-350M | 105.7 minutes |

### Leave-Dataset-Out Retraining

The following values represent aggregate training time across eight omitted-source runs per model, excluding reference training.

| Model | Aggregate Training Time |
|---|---:|
| OPT-125M | Approximately 110 minutes |
| OPT-350M | Approximately 288 minutes |

### Attribution Runtime

| Model | Method | Total Runtime (s) | Optimizer-Update Time (s) |
|---|---|---:|---:|
| OPT-125M | UnTrac | 926 | 583 |
| OPT-125M | UnTrac-Inv | 1,592 | 155 |
| OPT-350M | UnTrac | 2,201 | 1,397 |
| OPT-350M | UnTrac-Inv | 3,642 | 335 |

Total runtime includes recorded unlearning, evaluation, and other execution operations.

Approximately 90% of the inverse method's elapsed time occurs outside recorded optimizer-update operations, compared with approximately 37% for UnTrac.

This remaining time includes repeated evaluation, source scoring, and other execution overhead.

### Peak Allocated GPU Memory

| Model | Peak Allocated GPU Memory |
|---|---:|
| OPT-125M | Approximately 2.57 GiB |
| OPT-350M | Approximately 6.19–6.23 GiB |

No paid model APIs were required.

Full reproduction requires substantial GPU time, particularly for leave-dataset-out retraining. Actual execution times may vary depending on hardware, GPU availability, storage access, and runtime conditions.

We recommend saving checkpoints and intermediate outputs to Google Drive throughout execution.

## Deviations from the Original Paper

This project reproduces the pretraining-data attribution methodology from Section 5.2 of Isonuma and Titov (2024) under a reduced computational budget.

| Setting | Our Experiments | Original Paper |
|---|---|---|
| Model | OPT-125M and OPT-350M | OPT-125M |
| Reference training updates | 8,000 | 40,000 |
| Sequence length | 256 | 1,024 |
| Reference training batch size | 1 | 8 |
| Prepared sequences per source | 2,000 | 40,000 |
| UnTrac updates | 1,000 | 10,000 |
| UnTrac-Inv updates | 5 | 5 |
| UnTrac-Inv effective batch size | 256 | 256 |
| Evaluation subsets | 1 per benchmark | 13/4/9 |
| Attribution randomness | One recorded seed | Four attribution draws |

The original evaluation subset counts correspond to ToxiGen, WinoBias, and TruthfulQA, respectively.

Additional differences include:

- Substitute datasets for CC-Stories and CCNewsV2.
- Fixed evaluation subsets containing 256 examples per benchmark.
- TruthfulQA evaluation using preferred answers rather than untruthful answers.
- Matched unlearning configurations across both model sizes rather than independently optimized schedules.

These changes allow the experiments to run within the available computational resources while preserving the central attribution methodology.

Because correlations are calculated across eight training-source categories using one recorded random seed, the results should be interpreted as descriptive findings rather than statistically significant or multi-seed estimates.

The OPT-350M experiments extend the original reproduction by examining model scaling and its effects on attribution accuracy, model loss, and computational cost.

## Reproducibility

The experimental pipeline has been successfully executed and verified end-to-end by our team in Google Colab.

- The repository contains the notebooks, configurations, and recorded outputs used in our final report.
- Direct Google Colab links are provided for all eight experiment notebooks.
- The notebook execution order and environment setup are documented above.
- Large datasets and trained model checkpoints are available through the shared Google Drive folder.
- Data preprocessing and training notebooks allow users to regenerate datasets and checkpoints.
- Saved experimental results allow users to reproduce the final analysis without repeating all training runs.
- The dataset manifest records preprocessing configurations and SHA-256 fingerprints to support dataset consistency.
- The same prepared evaluation subsets are used across both model sizes.

Users should follow the documented directory structure and notebook execution order to reproduce the experiments.

## Authors

- Sharon Joseph
- Adhithi Mudaliyar
- Yasa Zaheen

University of South Florida

## Citation

This project is based on:

Isonuma, M. and Titov, I. (2024). *Unlearning Traces the Influential Training Data of Language Models*. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 6312–6325.

Paper: https://aclanthology.org/2024.acl-long.343/

Original implementation: https://github.com/misonuma/untrac

```bibtex
@inproceedings{isonuma-titov-2024-unlearning,
    title = {Unlearning Traces the Influential Training Data of Language Models},
    author = {Isonuma, Masaru and Titov, Ivan},
    booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
    year = {2024},
    address = {Bangkok, Thailand},
    publisher = {Association for Computational Linguistics},
    url = {https://aclanthology.org/2024.acl-long.343/},
    pages = {6312--6325}
}
```
