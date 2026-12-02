# AI for Security: Group Assignment 2025/26

Python notebook analysing a public cybersecurity dataset: summary statistics, visualisation, supervised and unsupervised learning, anomaly detection.

- Assignment text: [docs/assignment-2025-26.md](docs/assignment-2025-26.md)
- Previous year, for comparison only: [docs/assignment-2024-25.md](docs/assignment-2024-25.md)

## Status

| Item | Status |
|---|---|
| Group (3 to 4 members) | TODO |
| Chosen dataset | TODO |
| Notebook | TODO |
| Presentation (10 min, notebook only, no slides) | TODO |

## Layout

```
docs/        assignment text
notebooks/   analysis notebook(s)   (to create)
data/        local datasets, not committed
```

Datasets are large and are not committed: download them into `data/` (ignored by git).

## Setup

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m ipykernel install --user --name ai4s --display-name "Python (ai4s .venv)"
```

Then open `AI_Project.ipynb` with the "Python (ai4s .venv)" kernel. PyTorch comes from the CUDA 13.2 index (NVIDIA driver with CUDA 13.2 or newer); `meta-llama/Llama-Prompt-Guard-2-86M` is gated, so accept its license on Hugging Face and run `hf auth login` once.
