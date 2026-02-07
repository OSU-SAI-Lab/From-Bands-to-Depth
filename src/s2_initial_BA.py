# coding: utf-8


# From Bands to Depth: Understandig Bathymetry Decisions on Sentinel2
# Email: chowdhury.207@osu.edu

# This script trains the Swin-BathyUnet model on Sentinel-2 tiles paired with SfM and LiDAR depths, using a boundary-weighted RMSE loss, 
# extensive data augmentation, and a cosine-annealed Adam optimizer. After training, it runs tile-wise inference, evaluates the model with comprehensive depth-error metrics 
# and exports predictions as georeferenced GeoTIFFs and visualization PNGs. Finally, it performs post-hoc explainability via leave-one-band-out (LOBO) band importance and 
# spectral-ratio analyses, saving all diagnostics (JSON/CSV) into a structured results folder.

# Many thanks to the existing codebase of Swin-BathyUnet by P. Agrafiotis and B. Demir and MagicBathyNet dataset.
# If you use this code please cite our paper: Satyaki Roy Chowdhury, Aswathnarayan Radhakrishnan, Hari Subramoni, "From Bands to Depth: Understandig Bathymetry Decisions on Sentinel2" arXiv preprint arXiv:2504.11416 (2025).


# General imports
import os
import re, random
from glob import glob
import sys
import time
import random
import csv
import itertools
import numpy as np
import numpy.ma as ma
import scipy
import scipy.ndimage

# Image processing
from skimage import io, transform
from skimage.transform import resize, rotate

# PyTorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import torch.optim as optim
import torch.optim.lr_scheduler
import torch.nn.init
from torch.autograd import Variable
from torchvision.transforms import RandomCrop, Resize
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as F2
from torch.autograd import Variable
import math

from scipy.ndimage import distance_transform_edt

import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

# Metrics
from sklearn.metrics import confusion_matrix, precision_score, recall_score, mean_squared_error

# Additional libraries
from glob import glob
from tqdm.auto import tqdm   # picks terminal bar when no notebook/widgets
from IPython.display import clear_output
import rasterio
from osgeo import gdal
import cupy as cp
import rasterio
import json
from datetime import datetime

# Project-specific imports
from bathymetry.swin_bathyunet import *
from bathymetry.analysis_band_importance import band_importance_lobo
from bathymetry.analysis_spectral_ratios import run_spectral_ratio_analysis
# Dataset class
from scipy.ndimage import gaussian_filter
from skimage.transform import resize as sk_resize

random.seed(1)

def resize_chw_to_hw(x_chw: np.ndarray, target_hw: tuple[int,int], order=1) -> np.ndarray:
    """
    Resize a CHW array to given (H,W). Uses bilinear (order=1) by default.
    Returns CHW.
    """
    C, H, W = x_chw.shape
    Ht, Wt = target_hw
    x_hwc = np.transpose(x_chw, (1, 2, 0))
    x_hwc = sk_resize(x_hwc, (Ht, Wt), order=order, preserve_range=True, anti_aliasing=True).astype('float32')
    return np.transpose(x_hwc, (2, 0, 1))


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.cuda.init()

def _fmt_hms(total_seconds: float) -> str:
    total_seconds = int(total_seconds)
    m, s = divmod(total_seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def make_logger(log_path):
    def log(msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        try:
            with open(log_path, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass  # don't crash if the file can't be written
    return log

def get_random_pos(img, window_shape):
    """ Extract of 2D random patch of shape window_shape in the image """
    w, h = window_shape
    W, H = img.shape[-2:]
    x1 = random.randint(0, W - w)
    x2 = x1 + w
    y1 = random.randint(0, H - h)
    y2 = y1 + h
    return x1, x2, y1, y2

def sliding_window(top, step=10, window_size=(20,20)):
    """ Slide a window_shape window across the image with a stride of step """
    for x in range(0, top.shape[0], step):
        if x + window_size[0] > top.shape[0]:
            x = top.shape[0] - window_size[0]
        for y in range(0, top.shape[1], step):
            if y + window_size[1] > top.shape[1]:
                y = top.shape[1] - window_size[1]
            yield x, y, window_size[0], window_size[1]

def count_sliding_window(top, step=10, window_size=(20,20)):
    """ Count the number of windows in an image """
    c = 0
    for x in range(0, top.shape[0], step):
        if x + window_size[0] > top.shape[0]:
            x = top.shape[0] - window_size[0]
        for y in range(0, top.shape[1], step):
            if y + window_size[1] > top.shape[1]:
                y = top.shape[1] - window_size[1]
            c += 1
    return c

def grouper(n, iterable):
    """ Browse an iterator by chunk of n elements """
    it = iter(iterable)
    while True:
        chunk = tuple(itertools.islice(it, n))
        if not chunk:
            return
        yield chunk

def metrics_test(predictions, gts, mask):

    # Ensure inputs are on the GPU
    predictions = cp.asarray(predictions)
    gts = cp.asarray(gts)
    mask = cp.asarray(mask)
    # Exclude 0 values from calculation
    non_zero_mask = mask != 0

    # Calculate RMSE, MAE, and collect predictions and targets
    rmse = cp.sqrt(cp.mean(((predictions - gts) ** 2)[non_zero_mask]))*-norm_param_depth
    mae = cp.mean(cp.abs((predictions - gts)[non_zero_mask]))*-norm_param_depth
    std_dev = cp.std((predictions - gts)[non_zero_mask])*-norm_param_depth

    print("RMSE : {:.3f}m".format(rmse))
    print("MAE : {:.3f}m".format(mae))
    print("Std_Dev : {:.3f}m".format(std_dev))
    print("---")

    return rmse

def metrics(predictions, gts):

    # Ensure inputs are on the GPU
    predictions = cp.asarray(predictions)
    gts = cp.asarray(gts)

    # Exclude 0 values from calculation
    non_zero_mask = gts != 0

    # Calculate RMSE, MAE, and collect predictions and targets
    rmse = cp.sqrt(cp.mean(((predictions - gts) ** 2)[non_zero_mask]))*-norm_param_depth
    mae = cp.mean(cp.abs((predictions - gts)[non_zero_mask]))*-norm_param_depth
    std_dev = cp.std((predictions - gts)[non_zero_mask])*-norm_param_depth

    print("RMSE : {:.3f}m".format(rmse))
    print("MAE : {:.3f}m".format(mae))
    print("Std_Dev : {:.3f}m".format(std_dev))
    print("---")

    return rmse

def read_geotiff(filename, bidx=1):
    """
    RasterIO-only reader. Returns (array, profile).
    `bidx` is 1-based band index.
    """
    with rasterio.open(filename) as src:
        arr = src.read(bidx).astype('float32')
        profile = src.profile.copy()
    return arr, profile


def write_geotiff(filename, arr, ref_profile):
    """
    RasterIO-only writer. `ref_profile` is a rasterio profile (dict).
    """
    profile = ref_profile.copy()
    profile.update(
        dtype='float32',
        count=1,
        height=arr.shape[0],
        width=arr.shape[1],
        nodata=-9999.0
    )
    with rasterio.open(filename, 'w', **profile) as dst:
        dst.write(arr.astype('float32'), 1)


def depth_to_unit(arr, max_depth):
    """
    Convert a raw depth raster -> normalized [0,1] where 1.0 ~ max_depth (in magnitude).
    If all values are 0 (or no valid pixels), return zeros without emitting warnings.
    """
    a = arr.astype('float32', copy=False)
    out = np.zeros_like(a, dtype='float32')

    # Fast exit: no valid non-zero pixels
    nz = (a != 0)
    if not np.any(nz):
        return out  # all zeros, no warnings

    # Detect sign by median on valid pixels only
    med = np.nanmedian(a[nz])

    # Accept plausible depth range within 1.5x max_depth (tolerant)
    if med >= 0:
        valid = (a > 0) & (a <= 1.5 * max_depth)
        a = -a  # make depths negative
    else:
        valid = (a < 0) & (a >= -1.5 * max_depth)

    out[valid] = (-a[valid]) / float(max_depth)  # 0..1
    np.clip(out, 0.0, 1.0, out=out)
    return out


class MAGICBATHYNET_dataset(torch.utils.data.Dataset):
    """
    Dataset class for Swin-BathyUNet with Sentinel-2 multi-band imagery
    Handles 10-band S2 data, SfM-MVS depths, and LiDAR reference depths
    """
    
    def __init__(self, ids, img_files=None, sfm_files=None, lidar_files=None,
                 cache=False, augmentation=True, norm_param_depth=-14.556,
                 img_folder=None, sfm_folder=None, lidar_folder=None):
        super(MAGICBATHYNET_dataset, self).__init__()
        
        self.augmentation = augmentation
        self.cache = cache
        self.norm_param_depth = norm_param_depth
        self.max_depth = abs(float(norm_param_depth))
        
        # List of file paths
        self.img_files = img_files or [img_folder.format(id) for id in ids]
        self.sfm_files = sfm_files or [sfm_folder.format(id) for id in ids]
        self.lidar_files = lidar_files or [lidar_folder.format(id) for id in ids]
        
        # Sanity check: raise an error if some files do not exist
        for f in self.img_files + self.sfm_files + self.lidar_files:
            if not os.path.isfile(f):
                raise KeyError(f'{f} is not a file!')
        
        # Initialize cache dicts
        self.img_cache_ = {}
        self.sfm_cache_ = {}
        self.lidar_cache_ = {}
        
        # Sentinel-2 band configuration
        # B2(Blue), B3(Green), B4(Red), B8(NIR) at 10m
        # B5, B6, B7, B8A, B11, B12 resampled to 10m
        self.s2_bands = ['B2', 'B3', 'B4', 'B8', 'B5', 'B6', 'B7', 'B8A', 'B11', 'B12']
        self.n_bands = 10
        
    def __len__(self):
        # Default epoch size for training
        return len(self.img_files) * 2  # Can be adjusted based on training needs
    
    @staticmethod
    def normalize_sentinel2(data, method='reflectance'):
        """
        Normalize Sentinel-2 data
        
        Args:
            data: Raw S2 data array (C,H,W)
            method: 'reflectance' (divide by 10000) or 'percentile' (2-98 percentile)
        """
        if method == 'reflectance':
            # Standard S2 normalization - values typically 0-10000
            normalized = data / 10000.0
        elif method == 'percentile':
            # Robust percentile normalization per band
            normalized = np.zeros_like(data, dtype='float32')
            for i in range(data.shape[0]):
                band = data[i]
                p2, p98 = np.percentile(band[band > 0], [2, 98])
                normalized[i] = (band - p2) / (p98 - p2 + 1e-10)
        else:
            normalized = data
            
        return np.clip(normalized, 0, 1).astype('float32')
    
    @staticmethod
    def depth_to_unit(arr, max_depth):
        a = arr.astype('float32', copy=False)
        out = np.zeros_like(a, dtype='float32')

        nz = (a != 0)
        if not np.any(nz):
            return out

        med = np.nanmedian(a[nz])

        if med >= 0:
            valid = (a > 0) & (a <= 1.5 * max_depth)
            a = -a
        else:
            valid = (a < 0) & (a >= -1.5 * max_depth)

        out[valid] = (-a[valid]) / float(max_depth)
        return np.clip(out, 0, 1, out=out)

    
    @staticmethod
    def resize_chw_to_hw(x_chw, target_hw, order=1):
        """
        Resize a CHW array to given (H,W)
        """
        C, H, W = x_chw.shape
        Ht, Wt = target_hw
        x_hwc = np.transpose(x_chw, (1, 2, 0))
        x_hwc = sk_resize(x_hwc, (Ht, Wt), order=order, 
                         preserve_range=True, anti_aliasing=True).astype('float32')
        return np.transpose(x_hwc, (2, 0, 1))
    
    @classmethod
    def data_augmentation(cls, *arrays, flip=True, mirror=True, rotate=True):
        """
        Apply random augmentations to all input arrays
        """
        will_flip, will_mirror, will_rotate = False, False, False
        rotation_angle = 0
        
        if flip and random.random() < 0.5:
            will_flip = True
        if mirror and random.random() < 0.5:
            will_mirror = True
        if rotate and random.random() < 0.5:
            will_rotate = True
            rotation_angle = random.choice([90, 180, 270])
        
        results = []
        for array in arrays:
            # Vertical flip
            if will_flip:
                if len(array.shape) == 2:
                    array = array[::-1, :]
                else:
                    array = array[:, ::-1, :]
            
            # Horizontal mirror
            if will_mirror:
                if len(array.shape) == 2:
                    array = array[:, ::-1]
                else:
                    array = array[:, :, ::-1]
            
            # Rotation
            if will_rotate:
                if len(array.shape) == 2:
                    array = np.rot90(array, k=rotation_angle//90)
                else:
                    # For CHW format
                    array = np.rot90(array, k=rotation_angle//90, axes=(1, 2))
            
            results.append(np.copy(array))
        
        return tuple(results)
    
    def load_sentinel2(self, filepath):
        with rasterio.open(filepath) as src:
            s2_data = src.read().astype('float32')  # (C,H,W), here C=3
        return s2_data
    
    def __getitem__(self, i):
        """
        Get a training sample
        Returns: (data, sfm_depth, lidar_depth) as tensors
        """
        max_attempts = 10
        attempt = 0
        
        while attempt < max_attempts:
            random_idx = random.randint(0, len(self.img_files) - 1)
            attempt += 1
            
            try:
                # --- Load Sentinel-2 multi-band image ---
                if random_idx in self.img_cache_:
                    data = self.img_cache_[random_idx]
                else:
                    # Load S2 data
                    s2_data = self.load_sentinel2(self.img_files[random_idx])
                    
                    # Normalize S2 data
                    data = self.normalize_sentinel2(s2_data, method='reflectance')
                    
                    if self.cache:
                        self.img_cache_[random_idx] = data
                
                # --- Load SfM depth ---
                if random_idx in self.sfm_cache_:
                    label_sfm = self.sfm_cache_[random_idx]
                else:
                    sfm_raw = io.imread(self.sfm_files[random_idx]).astype('float32')
                    label_sfm = self.depth_to_unit(sfm_raw, self.max_depth)
                    if self.cache:
                        self.sfm_cache_[random_idx] = label_sfm
                
                # --- Load LiDAR depth ---
                if random_idx in self.lidar_cache_:
                    label_lidar = self.lidar_cache_[random_idx]
                else:
                    lidar_raw = io.imread(self.lidar_files[random_idx]).astype('float32')
                    label_lidar = self.depth_to_unit(lidar_raw, self.max_depth)
                    if self.cache:
                        self.lidar_cache_[random_idx] = label_lidar
                
                # --- Ensure spatial dimensions match ---
                Ht, Wt = label_sfm.shape
                if data.shape[1] != Ht or data.shape[2] != Wt:
                    data = self.resize_chw_to_hw(data, (Ht, Wt), order=1)
                
                # Resize lidar if needed
                if label_lidar.shape != (Ht, Wt):
                    label_lidar = sk_resize(label_lidar, (Ht, Wt), order=1, 
                                           preserve_range=True, anti_aliasing=True)
                
                # --- Apply data augmentation ---
                if self.augmentation:
                    data_p, label_sfm_p, label_lidar_p = self.data_augmentation(
                        data, label_sfm, label_lidar, flip=True, mirror=True, rotate=True
                    )
                else:
                    data_p, label_sfm_p, label_lidar_p = data, label_sfm, label_lidar
                
                # --- Validate data ---
                # Check for valid pixels (at least some non-zero values)
                if np.sum(label_sfm_p > 0) < 100:  # Too few valid pixels
                    continue
                
                # --- Convert to tensors ---
                data_p = torch.from_numpy(data_p).float()  # (10, H, W)
                label_sfm_p = torch.from_numpy(label_sfm_p).unsqueeze(0).float()  # (1, H, W)
                label_lidar_p = torch.from_numpy(label_lidar_p).unsqueeze(0).float()  # (1, H, W)
                
                return data_p, label_sfm_p, label_lidar_p
                
            except Exception as e:
                print(f"Error loading sample {random_idx}: {e}")
                if attempt >= max_attempts:
                    # Return a dummy sample rather than crash
                    print(f"Max attempts reached, returning dummy sample")
                    dummy_data = torch.zeros(self.n_bands, 720, 720)
                    dummy_label = torch.zeros(1, 720, 720)
                    return dummy_data, dummy_label, dummy_label
                continue



def test(net, test_ids):
    """
    Per-tile inference:
      - read S2 with rasterio as (C,H,W)
      - scale to [0,1] by /10000
      - resize to SfM size (Hsfm, Wsfm)
      - pad reflect, forward once, unpad
    Returns: list of (Hsfm, Wsfm) predictions in [0,1].
    """
    net.eval()
    preds = []
    with torch.no_grad():
        for id_ in tqdm(test_ids, total=len(test_ids), leave=False):
            # S2 -> (C,H,W) in [0,1]
            with rasterio.open(IMG_FOLDER.format(id_)) as src:
                x = src.read().astype('float32')
            x = np.clip(x / 10000.0, 0.0, 1.0)

            # Match SfM size
            sfm = io.imread(SFM_FOLDER.format(id_)).astype('float32')
            Ht, Wt = sfm.shape
            sy = Ht / x.shape[1]
            sx = Wt / x.shape[2]
            if (sy != 1.0) or (sx != 1.0):
                x = scipy.ndimage.zoom(x, (1, sy, sx), order=1)  # (C,Ht,Wt)

            # Pad, forward, unpad
            x_pad = np.pad(x, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
            inp = torch.from_numpy(x_pad[None, ...]).to(device).float()
            out = net(inp).squeeze().detach().cpu().numpy()   # (Ht+2p, Wt+2p)
            out = out[pad_size:-pad_size, pad_size:-pad_size] # (Ht, Wt)

            preds.append(out)
    return preds


class CustomLossW(nn.Module):
    def __init__(self, max_distance=5, min_distance=0, decay='linear'):
        super(CustomLossW, self).__init__()
        self.max_distance = max_distance
        self.min_distance = min_distance
        self.decay = decay

    def forward(self, output, depth, mask):
        
        def distance_transform_edt_cuda(mask):
            mask_np = mask.cpu().numpy()
            distances = np.zeros_like(mask_np, dtype=np.float32)

            for i in range(mask_np.shape[0]):
                distance_edt = distance_transform_edt(mask_np[i] == 1)
                distances[i] = distance_edt

            return torch.tensor(distances, device=mask.device) 
        distances = distance_transform_edt_cuda(mask)

        # Clip distances to min_distance and max_distance
        distances = torch.clamp(distances, min=self.min_distance, max=self.max_distance)

        # Calculate weights based on distances: smaller distance larger weight
        if self.decay == 'linear':
            weights = 1 - (distances - self.min_distance) / (self.max_distance - self.min_distance)
        elif self.decay == 'exponential':
            weights = torch.exp(-(distances - self.min_distance) / (self.max_distance - self.min_distance))
        
        # Apply a linear transformation to the weights to set the range
        min_weight = 1
        max_weight = 2
        weights = min_weight + (max_weight - min_weight) * (weights - torch.min(weights)) / (torch.max(weights) - torch.min(weights))
        
        # Set weights to zero where mask is zero
        weights = (weights) * mask.float()

        # Calculate the MSE loss
        mse_loss = nn.MSELoss(reduction='none').to(device)
        loss = mse_loss(output, depth)

        # Apply the weights
        weighted_loss = loss * weights
        weighted_loss = (weighted_loss * mask).sum()  # Sum over the unmasked elements
        non_zero_elements = mask.sum()
        rmse_loss_val = torch.sqrt(weighted_loss / non_zero_elements)

        return rmse_loss_val #, weights, distance_edt


#MagicBathyNet's Loss
class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()

    def forward(self, output, depth, mask):
        # Mask out areas with no annotations
        mse_loss = nn.MSELoss(reduction='none').to(device)
        loss = mse_loss(output, depth)
        loss = (loss * mask.float()).sum() # gives \sigma_euclidean over unmasked elements
        non_zero_elements = mask.sum()
        rmse_loss_val = torch.sqrt(loss / non_zero_elements)

        return rmse_loss_val

def train(net, optimizer, epochs, scheduler=None, save_epoch=1000):
    global epoch_folder
    # Prepare arrays sized to total iterations
    max_iterations = epochs * len(train_loader)
    losses = np.zeros(max_iterations, dtype=np.float32)
    mean_losses = np.zeros(max_iterations, dtype=np.float32)
    mean_rmse = np.zeros(max_iterations, dtype=np.float32)

    epoch_losses, epoch_rmse = [], []
    criterion = CustomLossW().to(device)
    fig_dir = os.path.join(epoch_folder, "train_figs")
    os.makedirs(fig_dir, exist_ok=True)

    iter_ = 0
    for e in range(1, epochs + 1):
        net.train()
        epoch_loss = 0.0
        epoch_batches = 0

        for batch_idx, (data, target, lidar) in enumerate(train_loader):
            data   = data.to(device)
            target = target.to(device)
            lidar  = lidar.to(device)
            optimizer.zero_grad()

            # Ensure shapes: data [B,C,H,W], target/lidar [B,1,H,W]
            if target.ndim == 3: target = target.unsqueeze(1)
            if lidar.ndim  == 3: lidar  = lidar.unsqueeze(1)

            # Masks
            target_mask = (target > 0).float()                     # [B,1,H,W]
            lidar_mask  = (lidar  > 0).float()                     # [B,1,H,W]
            data_mask   = (data   > 0).float().mean(1, keepdim=True)  # [B,1,H,W]

            combined_mask       = ((target_mask * data_mask) >= 0.5).float()
            lidar_combined_mask = ((lidar_mask  * data_mask) >= 0.5).float()

            # Skip if no valid pixels
            if torch.sum(combined_mask) == 0:
                continue

            # Clamp inputs/labels
            data   = torch.clamp(data,   0.0, 1.0)
            target = torch.clamp(target, 0.0, 1.0)

            # Forward
            output = net(data.float())

            # Guard NaNs
            if torch.isnan(output).any():
                print("NaN values in output; skipping batch.")
                continue

            loss = criterion(output, target, combined_mask) * loss_weight
            loss.backward()
            optimizer.step()

            if torch.isnan(loss):
                print("NaN loss detected; skipping logging for this batch.")
                continue

            # Bookkeeping
            losses[iter_] = loss.item()
            mean_losses[iter_] = np.mean(losses[max(0, iter_-100):iter_+1])
            mean_rmse[iter_]  = mean_losses[iter_] * (-norm_param_depth) / loss_weight

            epoch_loss += loss.item()
            epoch_batches += 1

            # Lightweight metrics + visualization every 100 iters
            if iter_ % 100 == 0:
                # to numpy (B,1,H,W) -> pick first sample
                out_np   = output.detach().cpu().numpy()[0, 0]   # (H,W)
                tgt_np   = target.detach().cpu().numpy()[0, 0]
                cm_np    = combined_mask.detach().cpu().numpy()[0, 0]

                # Valid region
                if np.sum(cm_np) > 0:
                    masked_pred = out_np * cm_np
                    masked_gt   = tgt_np * cm_np
                    try:
                        rmse_m = -norm_param_depth * metrics(masked_pred, masked_gt)
                    except Exception:
                        rmse_m = float("nan")
                else:
                    rmse_m = float("nan")

                # Prepare RGB preview safely (assume S2 bands are [B2,B3,B4] when C>=3)
                x = data.detach().cpu().numpy()[0]  # (C,H,W)
                if x.shape[0] >= 3:
                    rgb = np.stack([x[2], x[1], x[0]], axis=-1)  # B4,B3,B2
                else:
                    rgb = np.repeat(x[0][None, ...], 3, axis=0).transpose(1, 2, 0)
                rgb = np.clip(rgb, 0, 1)

                # Console log
                print(f"Train (epoch {e}/{epochs}) [{batch_idx}/{len(train_loader)} "
                      f"({100.0*batch_idx/len(train_loader):.0f}%)]\t"
                      f"Loss: {loss.item():.6f} | Mean RMSE (m): {rmse_m}")

                # Plots
                plt.close('all')
                # Loss curve
                fig1, ax1 = plt.subplots(figsize=(8, 5))
                ax1.plot(mean_losses[:iter_+1])
                ax1.set_title('Training Loss'); ax1.set_xlabel('Iteration'); ax1.set_ylabel('Loss')
                ax1.grid(True, alpha=0.3)

                # RMSE curve
                fig2, ax2 = plt.subplots(figsize=(8, 5))
                ax2.plot(mean_rmse[:iter_+1], label='vs SfM')
                ax2.set_title('Mean RMSE (m)'); ax2.set_xlabel('Iteration'); ax2.set_ylabel('RMSE (m)')
                ax2.grid(True, alpha=0.3); ax2.legend()

                # Sample panels
                fig3 = plt.figure(figsize=(16, 9))
                ax = fig3.add_subplot(1, 3, 1)
                ax.imshow(rgb); ax.set_title('S2 RGB'); ax.axis('off')

                ax = fig3.add_subplot(1, 3, 2)
                im = ax.imshow(tgt_np, cmap='viridis_r', vmin=0, vmax=1); ax.set_title('SfM (norm)'); plt.colorbar(im, ax=ax, fraction=0.046)

                ax = fig3.add_subplot(1, 3, 3)
                im = ax.imshow(out_np, cmap='viridis_r', vmin=0, vmax=1); ax.set_title('Pred (norm)'); plt.colorbar(im, ax=ax, fraction=0.046)

                plt.tight_layout()

                # Save occasionally to disk
                if iter_ % 1000 == 0 and iter_ != 0:
                    try:
                        fig2.savefig(os.path.join(fig_dir, f"validation_accuracy_e{e}.png"), dpi=150)
                        fig3.savefig(os.path.join(fig_dir, f"train_images_e{e}.png"), dpi=150)
                    except Exception as _:
                        pass

                plt.close('all')

            iter_ += 1
            del data, target, lidar, output, loss

        # Epoch aggregates
        if epoch_batches > 0:
            avg_loss = epoch_loss / epoch_batches
            epoch_losses.append(avg_loss)
            epoch_rmse.append(avg_loss * (-norm_param_depth) / loss_weight)

        # Save checkpoints
        if e % save_epoch == 0:
            os.makedirs(epoch_folder, exist_ok=True)
            torch.save(net.state_dict(), os.path.join(epoch_folder, f'model_epoch{e}'))

        if scheduler is not None:
            scheduler.step()

    # Final save + curves
    os.makedirs(epoch_folder, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(epoch_folder, 'model_final_initial'))

    plt.close('all')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(range(1, len(epoch_losses)+1), epoch_losses)
    ax1.set_title('Training Loss per Epoch'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.grid(True, alpha=0.3)
    ax2.plot(range(1, len(epoch_rmse)+1), epoch_rmse, color='tab:red')
    ax2.set_title('Training RMSE per Epoch'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('RMSE (m)'); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(epoch_folder, 'final_training_curves_initial.png'), dpi=300, bbox_inches='tight')
    plt.show()

    np.save(os.path.join(epoch_folder, 'epoch_losses_initial.npy'), np.array(epoch_losses, dtype=np.float32))
    np.save(os.path.join(epoch_folder, 'epoch_rmse_initial.npy'),   np.array(epoch_rmse,   dtype=np.float32))
    np.save(os.path.join(epoch_folder, 'iteration_losses_initial.npy'),     losses[:iter_])
    np.save(os.path.join(epoch_folder, 'iteration_mean_losses_initial.npy'), mean_losses[:iter_])
    np.save(os.path.join(epoch_folder, 'iteration_rmse_initial.npy'),        mean_rmse[:iter_])


def test_and_visualize(net, test_ids):
    """
    Test the network on test_ids and create visualization pairs of input and prediction.
    Reads Sentinel-2 with rasterio as (C,H,W), normalizes by /10000, and upsamples to LiDAR GT size if available.
    """
    net.eval()
    all_preds, all_inputs, all_gts = [], [], []

    MAX_DEPTH = abs(float(norm_param_depth))
    vis_dir = os.path.join(epoch_folder, 'test_results_initial')
    os.makedirs(vis_dir, exist_ok=True)

    with torch.no_grad():
        for id_ in tqdm(test_ids, desc="Testing", total=len(test_ids)):
            # Read S2 (C,H,W) and normalize to [0,1]
            with rasterio.open(IMG_FOLDER.format(id_)) as src:
                x = src.read().astype('float32')  # (C,H,W), C may be 3
            x = np.clip(x / 10000.0, 0.0, 1.0)

            # Try to read LiDAR GT for alignment (Hgt,Wgt)
            gt_lidar = None
            try:
                gt_raw = io.imread(LIDAR_FOLDER.format(id_)).astype('float32')
                gt_lidar = depth_to_unit(gt_raw, MAX_DEPTH)  # (Hgt,Wgt) in [0,1]
            except Exception:
                gt_lidar = None

            # If GT exists and sizes differ, upsample S2 to match GT size
            C, H, W = x.shape
            if gt_lidar is not None and (H != gt_lidar.shape[0] or W != gt_lidar.shape[1]):
                sy = gt_lidar.shape[0] / H
                sx = gt_lidar.shape[1] / W
                x = scipy.ndimage.zoom(x, (1, sy, sx), order=1)
                C, H, W = x.shape

            # Pad reflect
            x_pad = np.pad(x, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')

            # Forward
            inp_t = torch.from_numpy(x_pad[None, ...]).to(device)  # (1,C,H+2p,W+2p)
            pred  = net(inp_t.float()).squeeze().detach().cpu().numpy()  # (H+2p,W+2p)
            pred  = pred[pad_size:-pad_size, pad_size:-pad_size]         # (H,W)

            # Store arrays
            all_preds.append(pred)
            # Build an RGB quicklook for figure
            if C >= 3:
                rgb = np.stack([x[2], x[1], x[0]], axis=-1)  # (H,W,3)
            else:
                rgb = np.repeat(x[0][None, ...], 3, axis=0).transpose(1, 2, 0)
            rgb = np.clip(rgb, 0, 1)
            all_inputs.append(rgb.astype('float32'))
            all_gts.append(gt_lidar if gt_lidar is not None else None)

    # Visualizations
    for i, (input_rgb, pred, gt) in enumerate(zip(all_inputs, all_preds, all_gts)):
        fig = plt.figure(figsize=(20, 6))

        # RGB input
        ax = fig.add_subplot(1, 4, 1)
        ax.imshow(input_rgb); ax.set_title(f'RGB Input - Test {test_ids[i]}'); ax.axis('off')

        # Prediction (meters)
        ax = fig.add_subplot(1, 4, 2)
        pred_depth = pred * MAX_DEPTH
        im = ax.imshow(pred_depth, cmap='viridis_r', vmin=0, vmax=MAX_DEPTH)
        ax.set_title('Predicted Depth (m)'); plt.colorbar(im, ax=ax, shrink=0.8)

        # GT & diff (if available)
        if gt is not None:
            ax = fig.add_subplot(1, 4, 3)
            gt_depth = gt * MAX_DEPTH
            im = ax.imshow(gt_depth, cmap='viridis_r', vmin=0, vmax=MAX_DEPTH)
            ax.set_title('Ground Truth Depth (m)'); plt.colorbar(im, ax=ax, shrink=0.8)

            ax = fig.add_subplot(1, 4, 4)
            mask = (gt > 0) & (pred > 0)
            diff = np.zeros_like(pred_depth, dtype=np.float32)
            if np.any(mask):
                diff[mask] = (pred_depth - gt_depth)[mask]
                vmax = np.max(np.abs(diff[mask]))
            else:
                vmax = 1.0
            im = ax.imshow(diff, cmap='RdBu', vmin=-vmax, vmax=vmax)
            ax.set_title('Prediction - GT (m)'); plt.colorbar(im, ax=ax, shrink=0.8)

            # Simple metrics (valid regions)
            if np.any(mask):
                rmse = np.sqrt(np.mean((pred_depth[mask] - gt_depth[mask])**2))
                mae  = np.mean(np.abs(pred_depth[mask] - gt_depth[mask]))
                plt.figtext(0.5, 0.02, f'RMSE: {rmse:.3f} m, MAE: {mae:.3f} m', ha='center', fontsize=12)

        plt.tight_layout()
        out_png = os.path.join(vis_dir, f'test_result_{test_ids[i]}.png')
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.show()
        plt.close(fig)

    return all_preds, all_inputs, all_gts



def save_predictions_as_geotiff(net, test_ids, output_folder):
    """
    Save predictions as GeoTIFF files with proper georeferencing
    """
    net.eval()
    os.makedirs(output_folder, exist_ok=True)
    
    ratio = crop_size_t / WINDOW_SIZE[0]
    MAX_DEPTH = abs(float(norm_param_depth))

    with torch.no_grad():
        for id_ in tqdm(test_ids, desc="Saving GeoTIFFs", total=len(test_ids)):
            # Load original image to get georeferencing info
            original_img_path = IMG_FOLDER.format(id_)
            
            # Try to read georeferencing from the original image
            try:
                with rasterio.open(original_img_path) as src:
                    transform = src.transform
                    crs = src.crs
                    profile = src.profile.copy()
            except:
                # Fallback: try with GDAL
                try:
                    _, ds = read_geotiff(original_img_path, 1)
                    transform = ds.GetGeoTransform()
                    crs = ds.GetProjection()
                except:
                    print(f"Warning: Could not read georeferencing for {id_}")
                    transform = None
                    crs = None

            # Load and process image
            img = io.imread(original_img_path).astype('float32')
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=-1)
            img = img / 10000.0

            # Apply same preprocessing as training
            if ratio != 1.0:
                img = scipy.ndimage.zoom(img, (ratio, ratio, 1), order=1)

            img = np.pad(
                img,
                ((pad_size, pad_size), (pad_size, pad_size), (0, 0)),
                mode='reflect'
            )

            # Predict
            img_tensor = torch.from_numpy(img.transpose(2, 0, 1)[None, ...]).to(device)
            outs = net(img_tensor.float())
            pred = outs.squeeze().detach().cpu().numpy()

            # Remove padding
            pred = pred[pad_size:-pad_size, pad_size:-pad_size]
            
            # Convert to actual depth values (negative for bathymetry)
            pred_depth = -pred * MAX_DEPTH  # Negative depths in meters

            # Save as GeoTIFF
            output_path = os.path.join(output_folder, f'bathymetry_prediction_{id_}.tif')
            
            if transform is not None:
                # Use rasterio for better georeferencing support
                try:
                    profile.update({
                        'dtype': 'float32',
                        'count': 1,
                        'height': pred_depth.shape[0],
                        'width': pred_depth.shape[1],
                        'nodata': 0
                    })
                    
                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(pred_depth, 1)
                except:
                    # Fallback to GDAL
                    try:
                        write_geotiff(output_path, pred_depth.astype('float32'), ds)
                    except:
                        # Save without georeferencing
                        io.imsave(output_path, pred_depth.astype('float32'))
            else:
                # Save without georeferencing
                io.imsave(output_path, pred_depth.astype('float32'))
            
            print(f"Saved prediction for {id_} to {output_path}")


def evaluate_model(net, test_ids):
    """
    Comprehensive model evaluation with various metrics
    Fixed to handle small input sizes properly
    """
    net.eval()
    all_predictions = []
    all_ground_truths = []
    all_masks = []
    
    # Use the same parameters as training/testing
    ratio = crop_size_t / WINDOW_SIZE[0]
    MAX_DEPTH = abs(float(norm_param_depth))

    with torch.no_grad():
        for id_ in tqdm(test_ids, desc="Evaluating", total=len(test_ids)):
            try:
                # Load S2 image using rasterio (same as test function)
                with rasterio.open(IMG_FOLDER.format(id_)) as src:
                    x = src.read().astype('float32')
                x = np.clip(x / 10000.0, 0.0, 1.0)

                # Load ground truth
                try:
                    gt_raw = io.imread(LIDAR_FOLDER.format(id_)).astype('float32')
                    gt = depth_to_unit(gt_raw, MAX_DEPTH)
                except Exception as e:
                    print(f"Warning: Could not load ground truth for {id_}: {e}")
                    continue

                # Match SfM size (same logic as test function)
                try:
                    sfm = io.imread(SFM_FOLDER.format(id_)).astype('float32')
                    Ht, Wt = sfm.shape
                    sy = Ht / x.shape[1]
                    sx = Wt / x.shape[2]
                    if (sy != 1.0) or (sx != 1.0):
                        x = scipy.ndimage.zoom(x, (1, sy, sx), order=1)  # (C,Ht,Wt)
                        # Also resize GT to match
                        if gt.shape != (Ht, Wt):
                            gt = scipy.ndimage.zoom(gt, (sy, sx), order=1)
                except Exception as e:
                    print(f"Warning: Could not load SfM for size matching for {id_}: {e}")
                    # If can't load SfM, ensure x and gt have same spatial dims
                    if x.shape[1:] != gt.shape:
                        min_h = min(x.shape[1], gt.shape[0])
                        min_w = min(x.shape[2], gt.shape[1])
                        x = x[:, :min_h, :min_w]
                        gt = gt[:min_h, :min_w]

                # Check minimum size requirements
                min_size = 64  # Minimum size to avoid kernel size issues
                if x.shape[1] < min_size or x.shape[2] < min_size:
                    print(f"Skipping {id_}: image too small ({x.shape[1]}x{x.shape[2]}, minimum {min_size}x{min_size})")
                    continue

                # Apply same padding as test function
                x_pad = np.pad(x, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
                
                # Forward pass
                inp = torch.from_numpy(x_pad[None, ...]).to(device).float()
                pred = net(inp).squeeze().detach().cpu().numpy()   # (Ht+2p, Wt+2p)
                pred = pred[pad_size:-pad_size, pad_size:-pad_size] # (Ht, Wt)

                # Ensure pred and gt have same shape
                if pred.shape != gt.shape:
                    print(f"Warning: Shape mismatch for {id_}: pred {pred.shape} vs gt {gt.shape}")
                    min_h = min(pred.shape[0], gt.shape[0])
                    min_w = min(pred.shape[1], gt.shape[1])
                    pred = pred[:min_h, :min_w]
                    gt = gt[:min_h, :min_w]

                # Create mask for valid pixels
                mask = gt > 0

                # Skip if no valid pixels
                if not np.any(mask):
                    print(f"Skipping {id_}: no valid pixels in ground truth")
                    continue

                all_predictions.append(pred)
                all_ground_truths.append(gt)
                all_masks.append(mask)
                
            except Exception as e:
                print(f"Error processing {id_}: {e}")
                continue

    # Calculate comprehensive metrics
    if not all_predictions:
        print("No valid samples found for evaluation!")
        return None
        
    all_pred = np.concatenate([p[m] for p, m in zip(all_predictions, all_masks)])
    all_gt = np.concatenate([g[m] for g, m in zip(all_ground_truths, all_masks)])

    if len(all_pred) > 0:
        # Convert back to actual depth values
        all_pred_depth = all_pred * MAX_DEPTH
        all_gt_depth = all_gt * MAX_DEPTH

        rmse = np.sqrt(np.mean((all_pred_depth - all_gt_depth) ** 2))
        mae = np.mean(np.abs(all_pred_depth - all_gt_depth))
        std_dev = np.std(all_pred_depth - all_gt_depth)
        
        # Additional metrics
        # Avoid division by zero in MAPE calculation
        nonzero_gt = all_gt_depth != 0
        if np.any(nonzero_gt):
            mape = np.mean(np.abs((all_pred_depth[nonzero_gt] - all_gt_depth[nonzero_gt]) / all_gt_depth[nonzero_gt])) * 100
        else:
            mape = float('nan')
            
        # R² calculation
        ss_res = np.sum((all_gt_depth - all_pred_depth) ** 2)
        ss_tot = np.sum((all_gt_depth - np.mean(all_gt_depth)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else float('nan')
        
        print("=" * 50)
        print("COMPREHENSIVE EVALUATION RESULTS")
        print("=" * 50)
        print(f"RMSE:     {rmse:.3f} m")
        print(f"MAE:      {mae:.3f} m")
        print(f"Std Dev:  {std_dev:.3f} m")
        print(f"MAPE:     {mape:.2f} %" if not np.isnan(mape) else "MAPE:     N/A")
        print(f"R²:       {r2:.4f}" if not np.isnan(r2) else "R²:       N/A")
        print(f"Min Error: {np.min(all_pred_depth - all_gt_depth):.3f} m")
        print(f"Max Error: {np.max(all_pred_depth - all_gt_depth):.3f} m")
        print(f"Samples:  {len(all_pred):,}")
        print("=" * 50)

        return {
            'rmse': rmse,
            'mae': mae,
            'std_dev': std_dev,
            'mape': mape if not np.isnan(mape) else None,
            'r2': r2 if not np.isnan(r2) else None,
            'predictions': all_predictions,
            'ground_truths': all_ground_truths,
            'masks': all_masks
        }
    else:
        print("No valid samples found for evaluation!")
        return None

# Fix 1: JSON serialization error - Add conversion function
def convert_to_json_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj

# Fix 2: Missing import for spectral ratio analysis
def save_spectral_ratio_results(importance_results, output_path):
    """Save spectral ratio results with proper type conversion"""
    try:
        # Convert all numpy types to JSON-serializable types
        serializable_results = convert_to_json_serializable(importance_results)
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        print(f"Results saved to: {output_path}")
    except Exception as e:
        print(f"Error saving results: {e}")
        # Fallback: save as numpy array
        try:
            np.save(output_path.replace('.json', '.npy'), importance_results)
            print(f"Saved as numpy array: {output_path.replace('.json', '.npy')}")
        except:
            print("Failed to save results")

if __name__ == "__main__":

    # ----------------------------
    # Paths & basics
    # ----------------------------
    FOLDER = '/home/chowdhury.207/Swin-BathyUNet/MagicBathyNet/'
    sys.path.append(FOLDER)
    MAIN_FOLDER = FOLDER
    Main_Folder2='/home/chowdhury.207/From_Bands_to_Depth/Results'


    # Dataset/site config (Agia Napa)
    IMG_FOLDER = MAIN_FOLDER + 'agia_napa/img/s2_subset_339_431/img_{}.tif'
    SFM_FOLDER = MAIN_FOLDER + 'aerial_sfm/sfm_{}.tif'
    LIDAR_FOLDER = MAIN_FOLDER + 'agia_napa/depth/s2/depth_{}.tif'

    # Normalization - load if exists, otherwise create default
    norm_param_path = os.path.join(MAIN_FOLDER, 'agia_napa/norm_param_s2_an.npy')
    if os.path.exists(norm_param_path):
        norm_param = np.load(norm_param_path)
        # Ensure mins < maxs
        if np.any(norm_param[1] < norm_param[0]):
            norm_param = np.array([
                np.minimum(norm_param[0], norm_param[1]),
                np.maximum(norm_param[0], norm_param[1])
            ])
    else:
        print(f"Warning: Normalization parameters not found at {norm_param_path}")
        norm_param = np.array([[0, 0, 0], [255, 255, 255]])  # Default RGB normalization

    # Depth scaling (Agia Napa)
    norm_param_depth = -14.556  # -14.556 for Agia Napa, -5 for Puck Lagoon
    
    # CHANGE-1: choose area, set epochs & LR per paper
    AREA = "agia_napa"         # or "puck_lagoon"
    if AREA == "agia_napa":
        EPOCHS   = 30
        base_lr  = 2.5e-4
    elif AREA == "puck_lagoon":
        EPOCHS   = 60
        base_lr  = 1.25e-4
        # Update paths for Puck Lagoon if needed
        # IMG_FOLDER = MAIN_FOLDER + 'puck_lagoon/img/aerial/img_{}.tif'
        # SFM_FOLDER = MAIN_FOLDER + 'puck_lagoon/aerial_sfm/sfm_{}.tif'
        # LIDAR_FOLDER = MAIN_FOLDER + 'puck_lagoon/aerial_interpolated/interpolated_depth_{}.tif'
        # norm_param_depth = -5.0
    else:
        raise ValueError("AREA must be 'agia_napa' or 'puck_lagoon'")

    # Model/window/training knobs
    WINDOW_SIZE      = (720, 720)
    WINDOW_SIZE_sfm  = (720, 720)
    crop_size_t      = 720
    STRIDE           = 1
    BATCH_SIZE       = 1
    loss_weight      = 1.0
    pad_size         = 16

    # Output (ensure exists)
    epoch_folder = os.path.join(Main_Folder2, f'epoch_folder_{AREA}_withs2_initial_lobo')
    os.makedirs(epoch_folder, exist_ok=True)
    log_path = os.path.join(epoch_folder, "run_log.txt")
    log = make_logger(log_path)
    log(f"Run started | AREA={AREA} | EPOCHS={EPOCHS} | base_lr={base_lr} | device={device}")

    print(f"Training setup for {AREA}:")
    print(f"Epochs: {EPOCHS}, Learning rate: {base_lr}")
    print(f"Output folder: {epoch_folder}")

    # ----------------------------
    # Build ID list from filesystem
    # ----------------------------
    # Find all available image IDs from the IMG folder
    img_pattern = IMG_FOLDER.replace('{}', '*')
    img_paths = sorted(glob(img_pattern))
    
    if not img_paths:
        raise FileNotFoundError(f"No images found matching pattern: {img_pattern}")
    
    # Extract IDs from filenames
    train_images = []
    for path in img_paths:
        basename = os.path.splitext(os.path.basename(path))[0]
        # Extract ID from filename (assuming format: img_ID.tif)
        if '_' in basename:
            id_part = basename.split('_')[-1]
        else:
            id_part = basename.replace('img', '')
        train_images.append(id_part)

    # Keep only IDs that have all three files (RGB/SfM/LiDAR)
    valid_images = []
    for i in train_images:
        img_file = IMG_FOLDER.format(i)
        sfm_file = SFM_FOLDER.format(i)
        lidar_file = LIDAR_FOLDER.format(i)
        
        if (os.path.isfile(img_file) and 
            os.path.isfile(sfm_file) and 
            os.path.isfile(lidar_file)):
            valid_images.append(i)
        else:
            missing = []
            if not os.path.isfile(img_file): missing.append("IMG")
            if not os.path.isfile(sfm_file): missing.append("SFM")
            if not os.path.isfile(lidar_file): missing.append("LiDAR")
            print(f"Skipping ID {i}: missing {', '.join(missing)}")

    train_images = valid_images
    
    if not train_images:
        raise FileNotFoundError("No valid training images found with all required files")

    # Train/test split (80/20)
    # Use all images for both training and testing (no split)
    test_images = train_images
    train_ids = train_images
    test_ids = train_images
    num_train_images = len(train_images) * 2

    print(f"Total valid images: {len(train_images)}")
    print(f"Training images: {len(train_ids)}")
    print(f"Testing images: {len(test_ids)}")
    print("Tiles for training :", train_ids[:10], "..." if len(train_ids) > 10 else "")
    print("Tiles for testing  :", test_ids[:10], "..." if len(test_ids) > 10 else "")

    # ----------------------------
    # Dataset & DataLoader
    # ----------------------------
    CACHE = False
    print("Creating datasets...")
    train_set = MAGICBATHYNET_dataset(
        train_ids,
        img_folder=IMG_FOLDER,
        sfm_folder=SFM_FOLDER, 
        lidar_folder=LIDAR_FOLDER,
        cache=CACHE,
        augmentation=True,
        norm_param_depth=norm_param_depth
    )
    # Create dataloader
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    # Peek at one batch to get channel count
    sample_batch = next(iter(train_loader))[0]   # tuple: (data, target, lidar); take data
    C = sample_batch.shape[1]
    print(f"Detected input channels: {C}")
    
    print(f"Dataset created with {len(train_set)} samples")
    print(f"DataLoader with batch size: {BATCH_SIZE}")

    # ----------------------------
    # Model
    # ----------------------------
    net = UNetWithAttention(in_channels=C, out_channels=1).to(device)
    print(f"Model loaded on device: {device}")
    
    # Count parameters
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # ----------------------------
    # Optimizer & Scheduler
    # ----------------------------
    optimizer = optim.Adam(net.parameters(), lr=base_lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    print(f"Optimizer: Adam with lr={base_lr}")
    print(f"Scheduler: CosineAnnealingLR with T_max={EPOCHS}")

    # ----------------------------
    # Training Setup Verification
    # ----------------------------
    print("\nTraining setup verification:")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Crop size: {crop_size_t}")
    print(f"Pad size: {pad_size}")
    print(f"Loss weight: {loss_weight}")
    print(f"Norm param depth: {norm_param_depth}")

    # ----------------------------
    # Train
    # ----------------------------
    print(f"\nStarting training for {EPOCHS} epochs...")
    t_train0 = time.perf_counter()
    try:
        train(net, optimizer, epochs=EPOCHS, scheduler=scheduler, save_epoch=10)
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        
        # Save model state even if training fails
        emergency_path = os.path.join(epoch_folder, 'model_emergency_save')
        torch.save(net.state_dict(), emergency_path)
        print(f"Emergency model save: {emergency_path}")
        raise
    
    t_train1 = time.perf_counter()
    train_secs = t_train1 - t_train0
    log(f"TRAINING FINISHED | elapsed={_fmt_hms(train_secs)} ({train_secs:.2f} s)")

    # Save final weights (train() should already save, but ensure we have model_final)
    final_path = os.path.join(epoch_folder, 'model_final_initial')
    if not os.path.exists(final_path):
        torch.save(net.state_dict(), final_path)
        print(f"Final model saved: {final_path}")

    # ----------------------------
    # Test / Inference
    # ----------------------------
    if test_ids:
        print(f"\nRunning inference on {len(test_ids)} test images...")
        try:
            # Load final model and run test
            net.load_state_dict(torch.load(final_path, map_location=device))
            all_preds = test(net, test_ids)

            print("Inference completed successfully!")

            # Additional evaluation if ground truth is available
            try:
                eval_results = evaluate_model(net, test_ids)
                if eval_results:
                    # Save evaluation results
                    eval_path = os.path.join(epoch_folder, 'evaluation_results_initial.json')
                    eval_summary = {
                        k: float(v) if isinstance(v, (int, float, np.number)) else v
                        for k, v in eval_results.items()
                        if isinstance(v, (int, float, np.number))
                    }
                    with open(eval_path, 'w') as f:
                        json.dump(eval_summary, f, indent=2)
                    print(f"Evaluation results saved: {eval_path}")

                    # --- Band importance (LOBO) analysis ---
                    try:
                        analysis_dir = os.path.join(epoch_folder, 'analysis')
                        os.makedirs(analysis_dir, exist_ok=True)

                        imp = band_importance_lobo(
                            net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
                            norm_param_depth=norm_param_depth, pad_size=pad_size,
                            device=device, neutral='mean'
                        )

                        print("Baseline RMSE:", imp['baseline_rmse'])
                        for b, rmse_full, rmse_b, delta in imp['per_band']:
                            print(f"Band {b}: RMSE no-band={rmse_b:.3f} | Δ={delta:.3f}")

                        # Save to JSON with proper type conversion
                        lobo_results = {
                            'baseline_rmse': float(imp['baseline_rmse']),
                            'per_band': [
                                {
                                    'band': int(b),
                                    'rmse_full': float(rmse_full),
                                    'rmse_without_band': float(rmse_b),
                                    'delta': float(delta),
                                } for (b, rmse_full, rmse_b, delta) in imp['per_band']
                            ]
                        }
                        
                        with open(os.path.join(analysis_dir, 'band_importance_lobo.json'), 'w') as f:
                            json.dump(lobo_results, f, indent=2)

                        # Save to CSV
                        with open(os.path.join(analysis_dir, 'band_importance_lobo.csv'), 'w', newline='') as f:
                            w = csv.writer(f)
                            w.writerow(['band', 'rmse_full', 'rmse_without_band', 'delta'])
                            for (b, rmse_full, rmse_b, delta) in imp['per_band']:
                                w.writerow([b, rmse_full, rmse_b, delta])

                        print(f"LOBO results saved in: {analysis_dir}")

                    except Exception as e:
                        print(f"LOBO band-importance failed: {e}")
                    
                    try:
                        print("\n" + "="*50)
                        print("SPECTRAL RATIO ANALYSIS")
                        print("="*50)
                        
                        ratio_analysis_dir = os.path.join(analysis_dir, 'spectral_ratios')
                        os.makedirs(ratio_analysis_dir, exist_ok=True)
                        
                        correlations, importance = run_spectral_ratio_analysis(
                            net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
                            ratio_analysis_dir, norm_param_depth=norm_param_depth, 
                            pad_size=pad_size, device=device
                        )
                        
                        # Convert results to JSON-serializable format
                        correlations_serializable = convert_to_json_serializable(correlations)
                        importance_serializable = convert_to_json_serializable(importance)
                        
                        # Save with proper error handling
                        try:
                            with open(os.path.join(ratio_analysis_dir, 'correlations.json'), 'w') as f:
                                json.dump(correlations_serializable, f, indent=2)
                            with open(os.path.join(ratio_analysis_dir, 'importance.json'), 'w') as f:
                                json.dump(importance_serializable, f, indent=2)
                        except Exception as json_err:
                            print(f"JSON save failed: {json_err}, saving as numpy arrays")
                            np.save(os.path.join(ratio_analysis_dir, 'correlations.npy'), correlations)
                            np.save(os.path.join(ratio_analysis_dir, 'importance.npy'), importance)
                        
                        print(f"Spectral ratio analysis completed and saved in: {ratio_analysis_dir}")
                        
                    except Exception as e:
                        print(f"Spectral ratio analysis failed: {e}")
                        import traceback
                        traceback.print_exc()

            except Exception as e:
                print(f"Evaluation failed: {e}")

        except Exception as e:
            print(f"Inference failed: {e}")
            import traceback
            traceback.print_exc()
            all_preds = None

    # ----------------------------
    # Simplified Inference Pipeline
    # ----------------------------
    # Define output directory for inference results
    output_dir = os.path.join(epoch_folder, 'inference_results_initialworkflow')
    os.makedirs(output_dir, exist_ok=True)
    
    if 'all_preds' in locals() and all_preds:
        print("\nProcessing inference results...")
        ratio = crop_size_t / WINDOW_SIZE[0]
        
        for p, id_ in zip(all_preds, test_ids):
            img = p * norm_param_depth
            
            # Resize back to original size
            if ratio != 1.0:
                img = scipy.ndimage.zoom(img, (1/ratio, 1/ratio), order=1)
            
            # Display prediction
            plt.imshow(img, cmap='viridis')
            plt.colorbar(label='Depth (m)')
            plt.title(f'Bathymetry Prediction - Tile {id_}')
            plt.show()
            
            # Save as GeoTIFF using reference image
            try:
                ref_path = IMG_FOLDER.format(id_)
                out_path = os.path.join(output_dir, f'inference_tile_{id_}.tif')
                
                # Read source for georeferencing
                try:
                    with rasterio.open(ref_path) as src:
                        profile = src.profile.copy()
                        rgb = src.read(out_dtype='float32')  # 3xHxW if 3 bands; else adjust
                        src_h, src_w = src.height, src.width
                except Exception as e:
                    print(f"Warning: Could not read georeferencing for {id_}: {e}")
                    # Use GDAL as fallback
                    try:
                        rgb, ds = read_geotiff(ref_path, 1)
                        if rgb.ndim == 2:
                            rgb = np.stack([rgb, rgb, rgb], axis=0)
                        src_h, src_w = rgb.shape[1], rgb.shape[2]
                        profile = {
                            'driver': 'GTiff',
                            'dtype': 'float32',
                            'nodata': -9999.0,
                            'width': src_w,
                            'height': src_h,
                            'count': 1,
                            'crs': None,
                            'transform': None
                        }
                    except Exception as e2:
                        print(f"Could not read {ref_path} with GDAL either: {e2}")
                        continue
                
                # Match size if needed
                if img.shape != (src_h, src_w):
                    zy = src_h / img.shape[0]
                    zx = src_w / img.shape[1]
                    img = scipy.ndimage.zoom(img, (zy, zx), order=1)
                
                # Create background mask: where all RGB bands are zero -> NODATA
                if rgb.ndim == 3 and rgb.shape[0] >= 3:
                    bg = (np.abs(rgb[:3]).sum(axis=0) == 0)
                elif rgb.ndim == 3:
                    bg = (np.abs(rgb).sum(axis=0) == 0)
                else:
                    bg = (np.abs(rgb) == 0)
                
                # Set NODATA outside valid mosaic
                nodata_value = -9999.0
                img_masked = img.copy()
                img_masked[bg] = nodata_value
                
                # Update profile and save GeoTIFF
                profile.update(dtype='float32', count=1, nodata=nodata_value)
                
                try:
                    with rasterio.open(out_path, 'w', **profile) as dst:
                        dst.write(img_masked.astype('float32'), 1)
                    print(f"Saved GeoTIFF: {out_path}")
                except Exception as e:
                    print(f"Failed to save GeoTIFF for {id_}: {e}")
                    # Save as simple TIFF without georeferencing
                    simple_path = os.path.join(output_dir, f"inference_tile_{id_}.tif")
                    io.imsave(simple_path, img_masked.astype('float32'))
                    print(f"Saved simple TIFF: {simple_path}")
                
                # Create quicklook PNG (mask it visually too)
                try:
                    shown = img.copy()
                    shown[bg] = np.nan
                    plt.figure(figsize=(10, 10))
                    plt.imshow(shown, cmap='viridis')
                    plt.colorbar(label='Depth (m)')
                    plt.title(f'Bathymetry Prediction - Tile {id_}')
                    plt.axis('off')
                    png_path = os.path.join(output_dir, f"inference_tile_{id_}.png")
                    plt.savefig(png_path, bbox_inches='tight', dpi=200)
                    plt.close()
                    print(f"Saved PNG: {png_path}")
                except Exception as e:
                    print(f"Failed to create PNG for {id_}: {e}")
                    
            except Exception as e:
                print(f"Error saving files for {id_}: {e}")
        
        # Clear GPU cache
        with torch.no_grad():
            torch.cuda.empty_cache()
    else:
        print("No test images available for inference.")

    print("\nTraining and inference pipeline completed!")
    print(f"All outputs saved in: {epoch_folder}")
    
    # Final summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Area: {AREA}")
    print(f"Training samples: {len(train_ids)}")
    print(f"Test samples: {len(test_ids)}")
    print(f"Epochs: {EPOCHS}")
    print(f"Final model: {final_path}")
    print(f"Outputs: {epoch_folder}")
    print(f"Inference results: {output_dir}")
    print("="*60)