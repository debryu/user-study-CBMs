# Asymmetric benefits of human-AI collaboration with Concept Bottleneck Models

[![arXiv](https://img.shields.io/badge/arXiv-2608.25581-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2608.25581)
[![Dataset: CUB study](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CBM--user--study--cub-yellow)](https://huggingface.co/datasets/NWeak/CBM-user-study-cub)
[![Dataset: email study](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CBM--user--study--emails-yellow)](https://huggingface.co/datasets/NWeak/CBM-user-study-emails)

<p align="center">
  <img src="docs/overview.png" alt="A Concept Bottleneck Model predicts concepts from a bird image and then a label; a user corrects a wrongly predicted concept and the label is updated" width="100%">
</p>

Official repository for the paper:

**[Asymmetric benefits of human-AI collaboration with Concept Bottleneck Models](https://arxiv.org/abs/2608.25581)** (arXiv:2608.25581).

Alessandro Bogani, Nicola Debole, Emanuele Marconato, Andrea Pugnana, Katya Tentori, Andrea Passerini

> Concept Bottleneck Models (CBMs) are interpretable neural networks that make predictions based on human-understandable concepts, allowing users to inspect and intervene on them. Although designed to support human-AI collaboration, their effectiveness in doing so remains largely untested. In two studies (N = 705) on email and bird-image classification tasks, we disentangle the effects of AI support, concept explanations, and interventions. In both studies, participants' concept interventions significantly improved model accuracy. When users made the final decision, however, CBM support did not significantly outperform the original model. Only a reconstructed configuration in which users modified the concepts and the model made the final prediction consistently outperformed both unaided users and the original model. These findings highlight that improving model and user accuracy are distinct goals that may require different approaches. They also suggest that effective human-AI collaboration may depend on designing decision architectures that leverage the respective strengths of users and models.

This repository contains the code for both experiments: bird species identification (CUB) and phishing email detection. It also provides access to all the datasets collected and used in the studies, including participants' responses.

## Datasets

All five datasets are available on the Hugging Face Hub.

| Dataset | Description | Size | License |
|---|---|---|---|
| [`NWeak/CBM-user-study-cub`](https://huggingface.co/datasets/NWeak/CBM-user-study-cub) | Participant responses from the CUB study | 568 / 342 / 3,420 rows (3 configs) | CC-BY-4.0 |
| [`NWeak/CBM-user-study-emails`](https://huggingface.co/datasets/NWeak/CBM-user-study-emails) | Participant responses from the email study | 417 / 363 / 3,552 rows (3 configs) | CC-BY-4.0 |
| [`NWeak/cub-mirror`](https://huggingface.co/datasets/NWeak/cub-mirror) | CUB images, CLIP embeddings, official labels and concepts | 4,796 / 1,198 / 5,794 | CUB research-use |
| [`NWeak/emails-mirror`](https://huggingface.co/datasets/NWeak/emails-mirror) | Email corpus, sentence embeddings, concept and label ground truth | 1,064 / 266 / 1,000 | CC-BY-4.0 (see below) |
| [`NWeak/emails-user-study`](https://huggingface.co/datasets/NWeak/emails-user-study) | Model concept activations and predictions for the 1,000 study emails | 1,000 | CC-BY-4.0 |

The CUB data are split across two repositories because we do not own the original CUB-200-2011 images. The `cub-mirror` repository contains only CUB-derived data, distributed under Caltech's non-commercial research-use terms (see Wah et al., 2011). Our contribution, including the participant responses, is published separately under CC-BY-4.0. The two datasets can be joined using `sample_idx`.

The email datasets are also based on an existing resource rather than an original corpus. Both derive from the **PhishingSpamDataSet** by Toth, Bisztray and Dubniczky, redistributed under its CC-BY-4.0 licence. See the [Acknowledgments](#acknowledgments) section for details on the original data and our contributions.

## Installation

The project requires [`uv`](https://docs.astral.sh/uv/). A GPU is recommended but not necessary to run the tutorials.

```bash
git clone git@github.com:debryu/user-study-CBMs.git
cd user-study-CBMs
uv sync
uv run huggingface-cli login
```

Running `uv sync` creates a `.venv` environment with a CUDA-enabled build of PyTorch, CQA, and OpenAI's CLIP. There is no need to download the datasets manually, as they are loaded directly from the Hugging Face Hub.

## Using the datasets

The following example shows how to load the datasets for both studies:

```python
from datasets import load_dataset

# Each study includes three versions of the same data
cub          = load_dataset("NWeak/CBM-user-study-cub",    "full",       split="test")  # 568
cub_clean    = load_dataset("NWeak/CBM-user-study-cub",    "clean_wide", split="test")  # 342
cub_long     = load_dataset("NWeak/CBM-user-study-cub",    "clean_long", split="test")  # 3,420

emails       = load_dataset("NWeak/CBM-user-study-emails", "full",       split="test")  # 417
emails_clean = load_dataset("NWeak/CBM-user-study-emails", "clean_wide", split="test")  # 363
emails_long  = load_dataset("NWeak/CBM-user-study-emails", "clean_long", split="test")  # 3,552
```

The paper's analyses use the `clean_wide` and `clean_long` configurations. These include 705 participants in total (342 from CUB and 363 from the email study) and 6,972 observations (3,420 + 3,552).

The email `clean_long` configuration includes two corrections made to the original data: email 268 is retained only in the NS and LO conditions, while email 751 is removed from LO and its model answer is corrected elsewhere. Before these corrections, the dataset contained 3,539 rows, corresponding to the 6,959 observations reported in arXiv version v1. The `full` configurations include all participants who started the study.

Each row contains data from one participant. In the `clean_long` configuration, each row instead corresponds to a participant-stimulus pair. For each of the 10 stimuli, the dataset records the stimulus presented, the correct answer, the model's prediction, and the participant's answer and confidence. It also includes the ground truth and model activations for each concept, the number of clicks on each concept, response times, the number of answer changes, and the time spent outside the browser tab.

Participant IDs are sequential integers and do not contain identifying information.

Both studies use the same `ExperimentalCondition` labels (`NoSupport`, `LabelOnly`, `NonInteractiveConcepts`, `InteractiveConcepts`), so the datasets can be combined directly.

### Joining participant responses with the stimuli

In the CUB participant dataset, `TestSampleIdx` identifies the corresponding `sample_idx` in the test split of `cub-mirror`. This makes it possible to retrieve the original image, concepts, and class label associated with each stimulus.

The wide configurations contain one index for each stimulus position (`StimX_TestSampleIdx`, where X ranges from 1 to 10). The long configuration uses a single `TestSampleIdx` column. A value of `-1` indicates that no stimulus was presented in that position.

```python
from datasets import load_dataset

resp = load_dataset("NWeak/CBM-user-study-cub", "clean_long", split="test").to_pandas()
cub  = load_dataset("NWeak/cub-mirror", split="test").to_pandas()

merged = resp.merge(cub, left_on="TestSampleIdx", right_on="sample_idx")
```

## Running the experiments

The two tutorial notebooks cover the complete experimental pipeline. Both load the required data directly from the Hugging Face Hub, so no local dataset or additional preprocessing is needed to run them.

- [`cub/notebooks/tutorial.ipynb`](cub/notebooks/tutorial.ipynb)
- [`emails/scripts/tutorial.ipynb`](emails/scripts/tutorial.ipynb)

Each notebook trains the concept classifiers and label predictor from scratch, evaluates the models end to end, and checks that the hand-computable linear formula reproduces the model predictions exactly.

The repository also includes the following scripts and notebooks:

| Path | Description |
|---|---|
| `cub/notebooks/generate_data.ipynb` | Generates the CUB stimuli used in the study |
| `cub/notebooks/train_model.ipynb` | Trains and evaluates the CUB models |
| `emails/scripts/preprocessing.ipynb` | Filters the email corpus, generates embeddings, and merges the 19 original concepts into 6 |
| `emails/scripts/train_concept_extractor2.ipynb` | Trains the email model, including regression-guard assertions |
| `{cub,emails}/scripts/report_test_accuracy.py` | Generates test-set accuracy tables |

Further details on preprocessing are available in [`cub/cub_preprocessing.md`](cub/cub_preprocessing.md) and [`emails/emails_preprocessing.md`](emails/emails_preprocessing.md). Dataset statistics are reported in [`DATASET_STATISTICS.md`](DATASET_STATISTICS.md).

## Cleaning the participant data

The paper's analyses use the cleaned datasets, which include 342 CUB participants and 363 email-study participants, for a total of 705.

Participants were excluded if their responses were blank or incomplete, if they failed either attention check, or if they left the browser tab more than three times across the 10 stimuli. The last criterion was used as a proxy for participants consulting external tools during the experiment.

The following scripts handle the preparation and verification of the participant data:

| Script | Description |
|---|---|
| `cub/scripts/push_user_study_to_hub.py` | Creates the three published CUB configurations from the official exports. It removes participants who never started the study and derives `TestSampleIdx` from the stimulus filenames. The `--dry-run` option prints the resulting tables without publishing them. |
| `cub/scripts/prepare_analysis_data.py` | Recreates the cleaned wide and long CUB datasets. This script has been superseded by the official cleaned files but is kept for reference. Its output was checked against the official cleaned files and found to be identical, including all 342 participants and their responses. |
| `emails/scripts/verify_participant_data.py` | Checks the cleaned and full email datasets before publication. It verifies that the 363 included participants are a subset of the original 417 and that all 54 exclusions are accounted for. |

For the CUB study, the attention checks are considered successful when `AttentionCheck1` is answered with `"Le Conte"` and confidence `1`, and `AttentionCheck2` with `"Savannah"` and confidence `13`. These correspond to the two extremes of the 1–13 confidence scale.

For further details, see:

- [`emails/PARTICIPANT_DATA_REPORT.md`](emails/PARTICIPANT_DATA_REPORT.md), which describes the exclusion counts and verification procedure.
- [`emails/DATASET_NOTES.md`](emails/DATASET_NOTES.md), which documents two known data-entry issues in the original email export.

## Reproducing the paper's figures and statistics

The [`paper_figures/`](paper_figures/README.md) directory contains the code needed to reproduce all figures and statistical analyses reported in the paper, using the published datasets. No local data are required.

Two implementations are provided and produce the same results. The first is organized into separate folders for each figure, with Python used for data processing and plotting and R for statistical analyses. The second is Alessandro Bogani's complete R analysis, available in `paper_figures/analyses_R/Analyses.R`, which is included unchanged.

The paper's statistical results are based on R, using **lme4 1.1-35.5** and **emmeans 1.10.4**. Python is used to independently recompute all results that do not rely on mixed models.

It is important to use these specific package versions. Several models produce singular fits, and using lme4 2.x can lead to differences in standard errors and, consequently, some p-values. These differences can appear even in the third decimal place (for example, `.382` instead of `.393`).

The [`paper_figures/README.md`](paper_figures/README.md) file explains these differences and provides instructions for installing the required versions.

## Repository layout

```text
cub/                  # Study 2: bird species identification
├── notebooks/        # tutorials, stimulus generation, and training
├── scripts/          # encoding, publishing, cleaning, and analysis
├── metadata/cub/     # class and concept name lists (tracked)
├── figures/
└── data/             # datasets and generated artifacts (gitignored; hosted on the Hub)

emails/               # Study 1: phishing detection, same structure
sosci_templates/      # SoSci Survey exports and stimuli for reproducing the studies
power_analysis/       # pre-registration power analysis (R)
paper_figures/        # paper figures and statistical analyses (Python + R)
pyproject.toml        # shared uv environment for the project
```

The `sosci_templates/` directory contains the SoSci Survey exports for both studies, allowing the original experiments to be reproduced as they were conducted. Instructions for importing them are available in [`sosci_templates/Readme.md`](sosci_templates/Readme.md).

Both `sosci_templates/` and `power_analysis/` were created by Alessandro Bogani ([@aleBogani](https://github.com/aleBogani)). The [`AUTHORS.md`](AUTHORS.md) file provides a breakdown of the contributions to the repository.

## Acknowledgments

### Emails experiment

The email corpus used in this study is not an original contribution of this project. It comes from the following dataset:

> Rebeka Toth, Tamas Bisztray, Richard A. Dubniczky.  
> *Constructing and Benchmarking: a Labeled Email Dataset for Text-Based Phishing and Spam Detection Framework.*  
> [arXiv:2511.21448](https://arxiv.org/abs/2511.21448),  
> [github.com/DataPhish/PhishingSpamDataSet](https://github.com/DataPhish/PhishingSpamDataSet)

The original **PhishingSpamDataSet**, which contains approximately 12,000 emails, provides the messages and their original annotations. These include the `Subject`, `Body`, `Sender`, and `URL(s)` fields; the phishing, spam, or legitimate `Type` label; the human or LLM-generated `Created by` flag; the original `Source` and `Year`; and the emotional appeal and motivation annotations (`LLM detected emotion` and `LLM detected motivation`).

The original dataset is released under CC-BY-4.0. We retain this licence and the required attribution when redistributing the data.

Our contributions to the email dataset include:

- Filtering the original corpus to obtain 2,330 usable emails (English-language, fewer than 400 words, and human-authored) and defining the fixed train/validation/test split.
- Generating sentence embeddings using `all-MiniLM-L6-v2`.
- Merging the original 19 emotion and motivation annotations into the 6 concepts used in the study (`concept_gts_f`).
- Training the concept and label predictors and publishing their outputs in `NWeak/emails-user-study`.
- Collecting the participant responses for our user study, published in `NWeak/CBM-user-study-emails`.

The only fields in the participant data that derive from the original annotations are the `FeatureN_GT` columns, which contain our merged emotion and motivation labels. The original dataset's attribution requirements therefore also apply to these columns. All other participant data were collected or generated as part of our study.

If you use the email data, please cite Toth et al. alongside this work.

### CUB experiment

The images and official class and concept annotations come from the CUB-200-2011 dataset:

> C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie.  
> *The Caltech-UCSD Birds-200-2011 Dataset.*  
> Technical Report CNS-TR-2011-001, California Institute of Technology, 2011.

The CUB-derived data are redistributed under Caltech's non-commercial research-use terms and are available in `NWeak/cub-mirror` only.

Our contributions include the CLIP encodings, the concept and label predictors, the participant responses, and a per-image check of the six concepts on the 20 stimuli.

The six concepts used in the study are warm-coloured eyebrow, warm-coloured chest, plain sides, crested head, white throat, and striped chest. They correspond to six of the 112 original CUB attributes, with labels adapted for participants.

In `NWeak/CBM-user-study-cub`, `FeatureN_GT` contains the species-level values of the six concepts from the original CUB annotations. These are the ground-truth values used in the paper. `FeatureN_GT_PerImage` contains our additional per-image checks, which are not used in the paper's analyses.

The participant responses are released under CC-BY-4.0. The CUB dataset provides the stimulus images (referenced rather than redistributed), the species labels in `CorrectAnswer`, and the species-level concept values in `FeatureN_GT`.

## Citation

If you use this repository or the datasets in your work, please cite the paper:

```bibtex
@misc{bogani2026cbm,
  title  = {Asymmetric benefits of human-AI collaboration with Concept Bottleneck Models},
  author = {Bogani, Alessandro and Debole, Nicola and Marconato, Emanuele
            and Pugnana, Andrea and Tentori, Katya and Passerini, Andrea},
  year   = {2026},
  eprint = {2608.25581},
  archivePrefix = {arXiv}
}
```
