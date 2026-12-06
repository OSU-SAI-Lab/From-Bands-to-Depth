# Contributing

Thank you for helping improve From Bands to Depth. This repository accompanies the WACV 2026 paper *From Bands to Depth: Understanding Bathymetry Decisions on Sentinel-2*. Useful contributions include bug reports, reproducibility fixes, documentation improvements, examples on new sites or datasets, and new bathymetry models or interpretability analyses built on the existing pipeline.

## Before contributing

1. Read the [README](README.md), especially *Usage*, which covers the expected input layout, depth normalization, and how to plug in your own model.
2. Set up an environment by following the README's installation steps (`conda env create -f requirements.yml` is recommended because it handles GDAL).
3. Check that the sample run works: download the pretrained weights as described in the README, then run `python src/CAM.py`.
4. Look through open issues and pull requests so you don't duplicate work.
5. For a substantial change, open an issue describing it before you start.
6. Do not submit credentials, private keys, restricted or proprietary datasets, or material you are not authorized to share.

## What can change, and where

| Area | What is accepted |
|---|---|
| [`src/bathymetry/`](src/bathymetry/) | Model architectures and the band-importance and spectral-ratio analyses. `swin_bathyunet*.py` derive from [Swin-BathyUNet](https://github.com/pagraf/Swin-BathyUNet). Keep the upstream attribution, and add a new model as a new file instead of changing the existing ones in place. |
| [`src/s2_initial.py`](src/s2_initial.py), [`src/CAM.py`](src/CAM.py) | Training, inference, and A-CAM-R scripts used for the paper. Bug fixes are welcome. If a change alters numerical results, say so in the pull request and explain why (see *Reproducibility* below). |
| [`sample_images/`](sample_images/) | Small demo tiles only. Do not add more data without discussing it in an issue first. |
| Documentation, examples, environment files | Improvements welcome. |

New models should follow the interface described in the README: input `(B, C, H, W)`, output a depth map `(B, 1, H, W)` in `[0, 1]`.

## Reproducibility

The scripts reproduce the results in the paper, so changes that affect them need extra care:

- Do not change default hyperparameters, normalization constants (for example `norm_param_depth`), or band handling just to suit a new site. Make them configurable instead, and keep the paper's values as the defaults.
- If a change alters the outputs (metrics, predicted GeoTIFFs, LOBO rankings, or A-CAM-R maps), run `python src/CAM.py` on the sample images before and after the change and report the difference in the pull request.
- Make code paths that depend on randomness seedable.

## Pull requests

A pull request should:

- Reference the related issue or explain the problem it addresses.
- Contain one coherent change.
- Explain how it was tested, at minimum by running `python src/CAM.py` on the sample images, and state whether the outputs changed.
- Update the README when user-visible behaviour, configuration, inputs, installation, or dependencies change.
- Name any new dependency and add it to both `requirements.txt` and `requirements.yml`.
- Replace user- or cluster-specific absolute paths with configurable ones.
- Leave out model weights, checkpoints, datasets, large binary files, and unlicensed material. Weights belong on the [Hugging Face model page](https://huggingface.co/rcsatyaki/Swin-BathyUnet) and are excluded by `.gitignore`.

Maintainers may ask for changes, defer a contribution, or decline it. Common reasons are that it falls outside the project's scope, changes the paper's results without justification, introduces data or security risks, or cannot be reviewed with the available resources.

## Data

Third-party datasets such as MagicBathyNet keep their own licenses and terms of use. Do not redistribute them in this repository: link to the original source and describe how to obtain the data.

## License and contributor rights

By submitting a contribution, you confirm that you have the right to submit it and that it may be distributed under this repository's [license](LICENSE). If your employer, institution, funder, or data provider places restrictions on your work, get their authorization before contributing.

## Code of conduct and security

Everyone taking part in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Do not report suspected vulnerabilities in a public issue: follow [SECURITY.md](SECURITY.md).
