# From Bands to Depth: Understanding Bathymetry Decisions on Sentinel 2 [WACV 2026]

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-555555.svg)](https://your-project-page-url)
[![Paper arXiv](https://img.shields.io/badge/Paper-arXiv-B31B1B.svg)](https://arxiv.org/abs/2601.12636)
[![Paper CvF](https://img.shields.io/badge/Paper-CvF-1E90FF.svg)](https://openaccess.thecvf.com/content/your_paper)


Overview
--------
This paper proposes a practical and interpretable satellite-derived bathymetry (SDB) framework using Sentinel-2 imagery and a Swin-Transformer-based U-Net (Swin-BathyUNet) to improve shallow-water depth estimation. While Swin-BathyUNet is already established in the literature as a strong baseline for accurate bathymetry, this work focuses on understanding how the model makes decisions: which Sentinel-2 bands matter most, how different bands contribute to predictions, which features in salient regions correlate with depth and identify the failure modes to allow model development and improve bathymetry prediction from satellite data in the future.


Features
- A structured training and inference script ```From_Bands_to_Depth/bandstodepth/s2_initial.py``` for utilising Sentinel-2 images.
- A leave-one-band-out analysis that ranks band importance in line with shallow-water optics
- An ablation-based CAM for satellite based depth estimation task (A-CAM-R) that yields spatially faithful explanations.

## Installations

### Setup Instructions

#### Option 1: Using Conda (Recommended)

This method handles all system-level dependencies including GDAL automatically.

1. **Clone the repository**
```bash
git clone https://github.com/OSU-SAI-Lab/From-Bands-to-Depth.git
cd From-Bands-to-Depth
```

2. **Create the environment from the provided YAML file**
```bash
conda env create -f requirements.yml
```

3. **Activate the environment**
```bash
conda activate bathy_env
```

4. **Verify installation**
```bash
python -c "import torch; import rasterio; import gdal; print('✓ All dependencies installed')"
```
If there is a problem or error for gdal, simply install via pip install GDAL.
#### Option 2: Using Pip (Manual Setup)

If you prefer pip or already have system dependencies:

1. **Create virtual environment**
```bash
python -m venv bathy_env
source bathy_env/bin/activate  # On Windows: bathy_env\Scripts\activate
```

2. **Install dependencies from requirements.txt**
```bash
pip install -r requirements.txt
```

3. **Install GDAL** (system-dependent)

   **Ubuntu/Debian:**
   ```bash
   sudo apt-get install gdal-bin libgdal-dev
   pip install GDAL==$(gdal-config --version)
   ```

   **macOS:**
   ```bash
   brew install gdal
   pip install GDAL
   ```

   **Windows:**
   Use conda instead (pip GDAL installation is problematic on Windows)

<!--
#### Option 3: Docker (Coming Soon)

```bash
docker build -t bathy-unet .
docker run --gpus all -it bathy-unet
```
-->

Usage
-----
1. What this code does, in practice
- Loads multi-band Sentinel-2 tiles (in this case it is just 3) plus paired SfM and LiDAR depth maps for a given site (e.g., Agia Napa).
- Normalizes the inputs (S2 reflectance → [0,1], depths → [0,1] using a maximum depth), trains the model with a boundary-weighted RMSE loss, and evaluates with standard depth metrics.
- Exports:
  - Georeferenced predicted bathymetry GeoTIFFs and PNG quicklooks.
  - Band importance (LOBO) and spectral-ratio analyses for model interpretability.

2. Input data format and image size
File types and layout
By default, the script expects:
```
MAIN_FOLDER = /home/.../Swin-BathyUNet/MagicBathyNet/

IMG_FOLDER   = MAIN_FOLDER + 'agia_napa/img/s2_subset_339_431/img_{}.tif'
SFM_FOLDER   = MAIN_FOLDER + 'aerial_sfm/sfm_{}.tif'
LIDAR_FOLDER = MAIN_FOLDER + 'agia_napa/depth/s2/depth_{}.tif'
```

For each tile ID <ID> you must have:
- img_<ID>.tif – multi-band Sentinel-2 image (read with rasterio as (C, H, W)).
- sfm_<ID>.tif – SfM-MVS depth raster (H × W).
- depth_<ID>.tif – LiDAR depth raster (H × W).
- The code auto-filters to only those IDs where all three files exist.
- Practically, it reads whatever bands exist in img_*.tif via rasterio.open(...).read() → (C, H, W).

The model is instantiated as:
```
sample_batch = next(iter(train_loader))[0]
C = sample_batch.shape[1]
net = UNetWithAttention(in_channels=C, out_channels=1).to(device)

```
Image size constraints:
- Training and inference both work on full tiles, not patches in this script.
- Typical configuration: ```IMAGE_SIZE = (720, 720)```; padding pad_size = 16.
- ```evaluate_model``` enforces a minimum size of 64 × 64 pixels to avoid kernel issues.
- For safety, you should aim for:
  - Height and width ≥ 64 pixels.
  - Preferably dimensions that are multiples of 16 or 32, since the U-Net backbone down/upsamples several times.
  - If SfM/LiDAR and S2 are not exactly the same shape, the code resamples them with ```scipy.ndimage.zoom``` to match.

3. Normalization and depth scaling (must be set per site)
- Depths (SfM and LiDAR) are converted to unit interval via:
```
norm_param_depth = -14.556  # Agia Napa
max_depth = abs(norm_param_depth)
depth_unit = depth_to_unit(raw_depth, max_depth)  # → [0,1]
```
where ```depth_to_unit```:
  - Detects sign (positive vs negative depths) from the median.
  - Flips as needed and scales by max_depth, clipping to [0,1].
If you change region / bathymetry range, you must adjust:
```norm_param_depth``` (e.g., -5.0 if max depth ~5 m).
Optionally recompute a region-specific ```norm_param_s2_*.npy``` for S2 normalization.

4. How to use this code with your own data
There are three things you must adapt:
- Folder templates and IDs
Adjust the folder templates in ```__main__```:
```
FOLDER      = '/path/to/your/dataset_root/'
MAIN_FOLDER = FOLDER

IMG_FOLDER   = MAIN_FOLDER + 'my_site/img/img_{}.tif'
SFM_FOLDER   = MAIN_FOLDER + 'my_site/sfm/sfm_{}.tif'
LIDAR_FOLDER = MAIN_FOLDER + 'my_site/depth/depth_{}.tif'
```
Requirements for your own data:
- S2 images:
  - Must be readable by rasterio (.tif strongly recommended).
  - Bands stacked as channels (C, H, W); reflectance roughly in [0, 10000] or adjust normalize_sentinel2.
- SfM and LiDAR depths:
  - io.imread-readable rasters (.tif, .png, etc.) with numeric depths.
  - Ideally aligned to S2; if not, the script will resample to match.
- Depth statistics
Set the correct norm_param_depth for your site:
```
norm_param_depth = -D_MAX   # e.g., -10.0 if your depths go to -10 m
```
You should choose ```D_MAX``` slightly larger than the maximum absolute depth magnitude you expect. The code also includes a tolerance of ```1.5 * max_depth inside depth_to_unit```.

- Training hyperparameters
Tune these depending on dataset size and difficulty:
```
AREA     = "my_site"
EPOCHS   = 30         # or more for larger datasets
base_lr  = 2.5e-4
BATCH_SIZE = 1 or 2   # increase if GPU memory allows
pad_size   = 16
```

5. How to plug in your own model architecture
You can swap out the Swin-BathyUnet model for any PyTorch model that you want to test out or build for Satellite Derived Bathymetry, just make sure that:
  - Accepts input of shape ```(B, C, H, W)```.
  - Outputs depth map of shape ```(B, 1, H, W) in [0,1]```.
- Step 1 – implement your model
Create a new python file, for example ```bathymetry/my_model.py:```
```
import torch
import torch.nn as nn

class MyBathymetryNet(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        # define your layers here
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            # ...
            nn.Conv2d(64, out_channels, 1)
        )

    def forward(self, x):
        return self.net(x)

```
- Step 2 – import and instantiate it
In the main script, replace:
```
from bathymetry.swin_bathyunet import *
...
net = UNetWithAttention(in_channels=C, out_channels=1).to(device)
```
with
```
from bathymetry.my_model import MyBathymetryNet
...
net = MyBathymetryNet(in_channels=C, out_channels=1).to(device)
```

Everything else (loss, optimizer, scheduler, training loop, evaluation, GeoTIFF export, LOBO, spectral ratios) remains compatible as long as your model conforms to the ```(B, C, H, W) → (B, 1, H, W)``` interface.

## Pretrained Model

The pretrained Swin-BathyUNet weights for Agia Napa is available on Hugging Face:

[Download model_final](https://huggingface.co/rcsatyaki/Swin-BathyUnet/tree/main)

You can download it from the command line as well:

```bash
huggingface-cli download rcsatyaki/Swin-BathyUNet \
    --include "model_final" --local-dir ./models
```

6. For an example implementation as in the paper, load the model above from Hugging Face and simply run: 
```
python src/CAM.py
```
Make sure the directory structure is as follows before running the script:
```bash
From_Bands_to_Depth/
├── sample_images/
├── src/
│   └── bathymetry/
├── Results/
├── model_final/
├── requirements.txt
├── requirements.yml
├── job.sh
└── README.md
```
This script runs inference on three sample images and saves the results. There is also a sample job file to run on HPC clusters in case any help is needed. If using that, make sure the slurm commands are according to your system and you give appropriate partition and account name for smooth execution. Make sure to include the correct file path after downloading the model and having the same directory structure as shown above.


Acknowledgements
----------------
We utilized code from:
- [Swin-BathyUNet](https://github.com/pagraf/Swin-BathyUNet). 

Thanks a lot for their wonderful work. We are also grateful to [Dr. Joachim Moortgat](https://earthsciences.osu.edu/people/moortgat.1) and Hsiao Jou Hsu for their constant support and guidance. We are also thankful for the generous support of the computational resources from the Arts and Sciences Technology Services (ASCTech).

Citation
--------
If you find this repository useful, please consider citing our work 📝 and giving a star 🌟 :

```bibtex
@misc{chowdhury2026bandsdepthunderstandingbathymetry,
      title={From Bands to Depth: Understanding Bathymetry Decisions on Sentinel-2}, 
      author={Satyaki Roy Chowdhury and Aswathnarayan Radhakrishnan and Hsiao Jou Hsu and Hari Subramoni and Joachim Moortgat},
      year={2026},
      eprint={2601.12636},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2601.12636}, 
}
```


