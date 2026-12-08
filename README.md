<h1 align="center">CountRight</h1>

<p align="center">
  An SDXL-based pipeline for count-conditioned image generation with cross-attention refinement.
</p>

<p align="center">
  <a href="#demo">Demo</a> ·
  <a href="#qualitative-comparisons">Qualitative comparisons</a> ·
  <a href="#environment-setup">Environment</a> ·
  <a href="#weight-files-download-required">Weights</a> ·
  <a href="#running">Running</a>
</p>

## Demo

Cross-attention refinement in action: **cats · target 4 · seed 571692**.

<p align="center">
  <img src="./dataset/demo/cats_num=4_seed=571692_cross_attn_process.gif" width="100%" alt="Animated target Gaussian, cross-attention refinement, and loss curve for cats" />
</p>

The overview below shows the full process for the same example: vanilla SDXL and CountRight outputs, mask postprocessing, the target Gaussian, cross-attention before and after refinement, and the loss curve.

<p align="center">
  <img src="./dataset/demo/cats_num=4_seed=571692_diagram.png" width="100%" alt="Static overview of masks, attention refinement, and image generation for cats" />
</p>

## Qualitative comparisons

Each row shares the same target count and seed across methods; CountRight is highlighted in the right column. The first row uses the same cats example as the Demo (target 4, seed 571692). Row labels give the requested count, e.g. “A picture of five backpacks.” The last row (cups) shows a case where the initial generation already contains the requested number of objects: CountRight detects the match and returns that image unchanged instead of re-generating it.

<p align="center">
  <a href="./dataset/figures/comparison_main.jpg">
    <img src="./dataset/figures/comparison_main.jpg" width="100%" alt="Qualitative comparison of SDXL, CountGen, Counting Guidance, Mitigating Count, and CountRight on twelve count-conditioned prompts" />
  </a>
</p>

<details>
<summary><b>Bad cases</b></summary>
<br>

CountRight still fails on some prompts, especially when the requested count is large (e.g. 10). The images below are unfiltered CountRight outputs that do not contain the requested number of objects.

<p align="center">
  <a href="./dataset/figures/comparison_bad_cases.jpg">
    <img src="./dataset/figures/comparison_bad_cases.jpg" width="100%" alt="Bad cases where CountRight does not produce the requested count of objects" />
  </a>
</p>

</details>




## Running

```bash
bash run.sh
```

The script will:

1. Run `pipeline/run_countright.py` (reading `dataset/CoCoCount.json`) to generate images into `outputs/`
2. Run `evaluation_script.py` (using YOLOv9 detection) to evaluate the results into `eval_output/`

## Weight Files (Download Required)

Due to GitHub's 100MB per-file limit, the following large weight files are not included in the repository. You need to place them at the corresponding paths before running:

| File                      | Size   | Destination Path                                             |
| ------------------------- | ------ | ------------------------------------------------------------ |
| `spatial_prior_predictor_checkpoint.pth` | 474 MB | `pipeline/mask_extraction/spatial_prior_predictor_weights/spatial_prior_predictor_checkpoint.pth` |
| `yolov9e.pt`              | 113 MB | `dataset/yolov9e.pt`                                         |

## Environment Setup

```bash
pip install -r requirements.txt
pip install -r evaluation_requirements.txt
python -m spacy download en_core_web_sm
```

The SDXL base model `stabilityai/stable-diffusion-xl-base-1.0` will be automatically downloaded from HuggingFace on the first run.
