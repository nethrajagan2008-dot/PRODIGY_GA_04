# Task-04: Image-to-Image Translation with cGAN (pix2pix)

Implementation of **pix2pix** (*Isola et al., 2017*), a conditional Generative Adversarial Network (cGAN) that learns paired image-to-image translation using a **U-Net Generator** and a **70×70 PatchGAN Discriminator**.

In this project, the model translates architectural **semantic label maps into realistic building facade photos** (`BtoA`) on the official **CMP Facades** dataset (400 train / 100 val / 106 test pairs).

---

## Project Structure

```text
task-04-pix2pix/
├── README.md              # Documentation, architecture, usage, and results
├── requirements.txt       # Python dependencies (no torchvision required)
├── models.py              # U-Net Generator, 70x70 PatchGAN Discriminator, loss & init
├── dataset.py             # Paired [A | B] dataset loader, jitter augmentation, visual grid helpers
├── prepare_data.py        # Downloads CMP Facades (or generates synthetic offline dataset)
├── train.py               # Full training loop, checkpoints, CSV log, plots, epoch samples
├── inference.py           # Evaluates on paired folders or translates a single input image
├── data/facades/          # Official CMP Facades dataset (train / val / test)
├── checkpoints/
│   ├── pix2pix_checkpoint.pt
│   └── generator.pt
└── outputs/
    ├── loss_curve.png
    ├── metrics.json
    ├── training_log.csv
    ├── samples/           # epoch_000.png, epoch_001.png, ..., epoch_020.png
    └── inference/         # Test-split comparisons + summary_grid.png
```

---

## Architecture & Objective

- **Generator (`UNetGenerator`)**: Recursive encoder-decoder U-Net with skip connections across all resolution levels, `LeakyReLU(0.2)` in encoder blocks, `ReLU` + `Dropout(0.5)` in inner decoder blocks, `BatchNorm2d` (or optional `InstanceNorm2d`), and `Tanh` output in `[-1, 1]`. Supports any power-of-two resolution ≥ 64 (`256×256` uses 8 downs matching `unet_256` from the paper; `128×128` uses 7 downs).
- **Discriminator (`PatchGANDiscriminator`)**: Conditional 70×70 PatchGAN taking concatenated `[condition, target_or_fake]` (`6` channels) and classifying overlapping image patches as real or fake (`30×30` patch grid at `256×256`, `14×14` at `128×128`).
- **Objective (`Pix2PixLoss`)**:
  - $\mathcal{L}_{D} = \frac{1}{2}\left[\mathcal{L}_{\text{BCE}}(D(x, y), 1) + \mathcal{L}_{\text{BCE}}(D(x, G(x)), 0)\right]$
  - $\mathcal{L}_{G} = \mathcal{L}_{\text{BCE}}(D(x, G(x)), 1) + \lambda \, \lVert y - G(x) \rVert_1$, with $\lambda = 100$
- **Optimization & Init**: Weights initialized from $\mathcal{N}(0, 0.02)$; Adam with `lr = 2e-4`, `betas = (0.5, 0.999)`, and linear learning-rate decay over the second half of training.

---

## Setup & Usage

### 1. Environment

```powershell
cd task-04-pix2pix
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Prepare Dataset

Download the official CMP Facades dataset (`facades.tar.gz`, ~28.8 MB):

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

Or generate a synthetic offline paired dataset for quick smoke tests:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --synthetic
```

### 3. Train

**Exact run executed for this submission (CPU):**

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data/facades --direction BtoA --image-size 128 --base-channels 16 --batch-size 4 --epochs 20 --sample-every 5 --lr 0.0002 --lambda-l1 100
```

**Full paper-default configuration (recommended on GPU):**

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data/facades --direction BtoA --image-size 256 --base-channels 64 --batch-size 1 --epochs 200 --sample-every 10
```

### 4. Inference

Evaluate on the held-out test split:

```powershell
.\.venv\Scripts\python.exe inference.py --checkpoint checkpoints/pix2pix_checkpoint.pt --input-dir data/facades/test --output-dir outputs/inference --num-samples 8
```

Translate a single semantic label image:

```powershell
.\.venv\Scripts\python.exe inference.py --checkpoint checkpoints/pix2pix_checkpoint.pt --input-image path/to/label.png --output-dir outputs/single
```

---

## Results (CMP Facades, 20 Epochs on CPU)

| Setting / Metric | Value |
| --- | --- |
| Dataset | CMP Facades (`train=400`, `val=100`, `test=106`) |
| Direction | `BtoA` (semantic label map → building facade photo) |
| Resolution / Channels | `128×128`, `base_channels=16`, `batch_size=4` |
| Parameters | Generator: `2,617,507` / Discriminator: `176,081` |
| Training Time (CPU) | `776.9 s` (~13 min for 20 epochs / 2,000 updates) |
| Val L1 (initial → epoch 20) | `0.3733` → `0.3555` |
| Val PSNR (initial → epoch 20) | `12.87 dB` → `12.88 dB` |
| Held-out Test (8 samples) | L1: `0.3288` / PSNR: `13.52 dB` |

> **Note on L1 / PSNR vs. visual quality**: At Epoch 1 the generator predicts smooth average colors (lowest pixel-wise L1 = `0.3349`, highest PSNR = `13.77 dB`). As the PatchGAN discriminator trains through Epoch 20, the generator adds sharp structural cues—windows, columns, cornices, balconies, doorways, and sky regions—trading mean-pixel smoothness for perceptual structure. For sharper textures with minimal `ConvTranspose2d` checkerboard artifacts, train longer at full `256×256` with `base_channels=64` on a GPU.

### Generated Outputs

- **Training curve**: [`outputs/loss_curve.png`](outputs/loss_curve.png)
- **Before training vs. Epoch 20**: [`outputs/samples/epoch_000.png`](outputs/samples/epoch_000.png) → [`outputs/samples/epoch_001.png`](outputs/samples/epoch_001.png) → [`outputs/samples/epoch_015.png`](outputs/samples/epoch_015.png) → [`outputs/samples/epoch_020.png`](outputs/samples/epoch_020.png)
- **Held-out test comparisons**: [`outputs/inference/summary_grid.png`](outputs/inference/summary_grid.png)

---

## References

1. Isola, P., Zhu, J.-Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR. [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)
2. Official PyTorch implementation: [junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)
3. CMP Facades dataset: [berkeley.edu pix2pix datasets](https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/)
