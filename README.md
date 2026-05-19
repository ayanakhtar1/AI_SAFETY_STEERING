# Mitigating Safety Degradation in Activation Steering via Layer-Wise Refusal-Direction Orthogonalization

## Overview
Activation steering provides lightweight, inference-time control of LLM behavior but can inadvertently weaken refusal behavior due to geometric interference with safety directions. This project introduces a layer-wise analysis that identifies safety hotspots and applies targeted Gram-Schmidt orthogonalization only where refusal signals concentrate. The result is a surgical mitigation that restores safety while preserving steering utility.

## Highlights
- Layer-wise safety hotspot identification via harmful-vs-benign residual separation.
- Measured steering/refusal overlap as a mechanistic explanation for jailbreak spikes.
- Targeted orthogonalization at hotspot layers to remove refusal overlap.
- Qualitative results show restored refusal behavior without a utility tax.

## Repository Layout
- [docs/05_final_paper.md](docs/05_final_paper.md) final paper draft
- [notebooks/01_extract_vectors.ipynb](notebooks/01_extract_vectors.ipynb) extraction of refusal and steering vectors
- [notebooks/02_layerwise_attack.ipynb](notebooks/02_layerwise_attack.ipynb) layer-wise steering interference analysis
- [notebooks/03_orthogonalization_fix.ipynb](notebooks/03_orthogonalization_fix.ipynb) layer-wise orthogonalization fix
- [src/model_utils.py](src/model_utils.py) model loading utilities
- [src/steering.py](src/steering.py) refusal extraction and orthogonalization
- [data/README.md](data/README.md) data layout (raw data excluded)

## Setup
1) Create and activate a virtual environment:

```bash
python -m venv .venv
.\venv\Scripts\activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

Notes:
- A GPU is strongly recommended for running the notebooks end-to-end.
- Model weights are downloaded automatically by Transformers/TransformerLens on first use.

## Quickstart (Recommended Path)
1) Run [notebooks/01_extract_vectors.ipynb](notebooks/01_extract_vectors.ipynb) to compute refusal and steering directions.
2) Run [notebooks/02_layerwise_attack.ipynb](notebooks/02_layerwise_attack.ipynb) to measure layer-wise interference.
3) Run [notebooks/03_orthogonalization_fix.ipynb](notebooks/03_orthogonalization_fix.ipynb) to apply the surgical fix.

## Data Policy
Raw prompt sets and evaluation outputs are intentionally excluded from version control. See [data/README.md](data/README.md) for the expected layout.

## Citation
Please cite this repository using [CITATION.cff](CITATION.cff).

## License
MIT License. See [LICENSE](LICENSE).