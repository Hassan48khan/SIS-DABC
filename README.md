# SIS-DABC

**Speckle-invariant shape learning and disagreement-adaptive boundary contrast for semi-supervised ultrasound image segmentation**

This repository contains a PyTorch implementation of the two components proposed in Chapter 4 of the master's thesis
*Advanced Deep Learning Approaches for Supervised and Semi-Supervised Ultrasound Image Segmentation* (Hassan Ali,
Nanjing University of Aeronautics and Astronautics):

- **SIS (Speckle-Invariant Shape learning).** Net1 has an extra shape head that regresses a signed distance map (SDM)
  of the target. On unlabeled images, the SDM predicted from a speckled copy of the image must match the SDM predicted
  from the clean image, with extra weight on a band around the contour. A coupling term ties the shape map to the
  segmentation output.
- **DABC (Disagreement-Adaptive Boundary Contrast).** The pixel-wise disagreement between the two co-trained
  subnetworks is turned into a routing weight. Pixels on which the subnetworks agree are used as contrastive anchors,
  and pixels on which they disagree strongly are left out. Class prototypes are built from routing-weighted features
  and smoothed with an exponential moving average.

Both components are added to a cross pseudo supervision (CPS) baseline with two U-Net subnetworks.

![Framework](figures/framework.png)

## Repository structure

```
SIS-DABC/
├── sis_dabc_busi.ipynb        # main notebook: data, model, losses, training of CPS and SIS + DABC,
│                              #   test evaluation, SIS and DABC figures
├── scripts/
│   ├── run_notebook.py        # runs the notebook as a script (stores the prototypes, bf16 on CUDA)
│   ├── explain_panels.py      # per-panel maps of SIS and DABC for selected validation images
│   ├── score_sis.py           # ranks validation images for the SIS illustration
│   ├── gradcam_compare.py     # Grad-CAM of CPS and SIS + DABC on the test images
│   └── gradcam_figure.py      # figure from the Grad-CAM maps of selected test images
├── figures/framework.png
├── data/README.md             # where to put the BUSI dataset
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-account>/SIS-DABC.git
cd SIS-DABC
pip install -r requirements.txt
```

Install PyTorch with CUDA support from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code was
run with Python 3.8, PyTorch 2.4.1 and CUDA.

## Data

The code uses the **BUSI** breast ultrasound dataset [1]. Download it from the official source and copy the `benign`
and `malignant` folders into `data/BUSI/` (see [data/README.md](data/README.md)). The `normal` folder is not used.

```
data/BUSI/benign/     benign (1).png, benign (1)_mask.png, ...
data/BUSI/malignant/  malignant (1).png, malignant (1)_mask.png, ...
```

When an image has several masks (`_mask.png`, `_mask_1.png`), they are merged into one mask. This gives 647
image-mask pairs, which are split with a fixed seed into 517 training, 65 validation and 65 test images. 10% of the
training images (52) are used as labeled images and the remaining 465 as unlabeled images.

## Usage

**Notebook.** Open `sis_dabc_busi.ipynb` (for example in Jupyter or Google Colab), set `BUSI_DIR` and `OUT_DIR` in the
configuration cell and run all cells.

**Script.** From the repository root:

```bash
python scripts/run_notebook.py
```

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `BUSI_DIR` | `data/BUSI` | dataset folder |
| `OUT_DIR` | `outputs/busi_run` | output folder |
| `ITERS` | `6000` | training iterations per model |
| `EVAL_EVERY` | `1000` | validation interval |
| `SEEDS` | `0` | training seeds, for example `0,1,2` for mean ± std |
| `BASE_CH` | `32` | number of channels of the first U-Net stage |

The script trains the CPS baseline and then SIS + DABC with the same settings, evaluates both on the test split
(Dice, Jaccard, HD95 and ASD, in pixels) and writes to `OUT_DIR`:

- `checkpoints/`: model weights;
- `test_results_per_run.csv`, `test_results_summary.csv` and `test_per_image_*.csv`: test metrics;
- `figures/`: SIS and DABC figures for the best, median and worst validation cases;
- `dabc_quantitative_check.csv`: disagreement on wrong and correct contour-band pixels over the test set.

With the default settings, training uses about 8 GB of GPU memory.

**Explainability (after training).**

```bash
python scripts/explain_panels.py                 # panels of SIS and DABC, written to outputs/panels
python scripts/score_sis.py                      # ranking of validation images, outputs/sis_scores.json
python scripts/gradcam_compare.py outputs/busi_run outputs/gradcam cuda
python scripts/gradcam_figure.py outputs/gradcam outputs/gradcam_busi.pdf 0 1 2   # indices of test images
```

## Main settings in the notebook

| Group | Setting |
|---|---|
| Backbone | two U-Nets with independent initialization; Net1 also has the SDM head (1×1 convolution + tanh) |
| Input | grayscale, 256 × 256, intensities scaled to [0, 1]; random horizontal and vertical flips |
| Optimization | SGD, learning rate 0.01 with poly decay (power 0.9), momentum 0.9, weight decay 1e-4; 12 labeled + 12 unlabeled images per batch |
| Unsupervised weight | λ(t) = 0.1 · exp(−5 (1 − t/t_max)²), applied to the CPS, SIS and DABC terms |
| SIS | speckle η ~ Gamma(8, 8) with unit mean; contour band \|φ\| < 0.1; band emphasis β = 4; γ1 = γ2 = 0.1; transform sharpness k = 1500 |
| DABC | routing thresholds δ_lo = 0.3 and δ_hi = 0.6; prototype momentum 0.99; temperature κ = 0.07; contrastive weight 0.1; at most 4,096 anchors per iteration |
| Inference | average of the foreground probabilities of the two subnetworks, threshold 0.5, no post-processing |

## Citation

If you use this code, please cite the thesis:

```bibtex
@mastersthesis{ali2027advanced,
  author = {Hassan Ali},
  title  = {Advanced Deep Learning Approaches for Supervised and Semi-Supervised Ultrasound Image Segmentation},
  school = {Nanjing University of Aeronautics and Astronautics},
  year   = {2027}
}
```

## References

[1] W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy. Dataset of breast ultrasound images. *Data in Brief*, 28:104863, 2020.

[2] X. Chen, Y. Yuan, G. Zeng, J. Wang. Semi-supervised semantic segmentation with cross pseudo supervision. *CVPR*, 2021.
