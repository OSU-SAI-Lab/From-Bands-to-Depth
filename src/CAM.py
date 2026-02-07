'''
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-shot runner:
A-CAM-R for Swin-BathyUNet + Faithfulness + Feature Diagnostics + CSV/JSON export
+ Depth-binned error statistics & plots

Outputs (under SAVE_DIR):
  • acamr_vis_<tile>.png                 — baseline RGB / Pred / LiDAR / A-CAM-R
  • diag_tile<TILE>_keep<P>.png          — diagnostics per retention level (features + tags)
  • acamr_summary.json                   — per-tile metrics, features, tags
  • feature_saliency_corr_by_tile.csv    — per-tile avg corr(saliency, feature)
  • depth_error_by_bin.csv               — depth-binned counts, MAE, RMSE, Bias
  • depth_error_by_bin.png               — MAE/RMSE vs depth bin + counts
  • depth_bias_by_bin.png                — mean error (bias) vs depth bin

Requires: numpy, torch, rasterio, scikit-image, scipy, matplotlib, tqdm
"""

import os, sys, glob, json, math, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import rasterio
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from skimage import io as skio
from skimage.filters import sobel, laplace
from skimage.feature import canny
from skimage.util import img_as_ubyte
from scipy.ndimage import gaussian_filter, uniform_filter
from tqdm.auto import tqdm

# ============== User Config ==============
FOLDER = '/home/chowdhury.207/Swin-BathyUNet/MagicBathyNet/'
sys.path.append(FOLDER)
MAIN_FOLDER = FOLDER
Main_Folder2='/home/chowdhury.207/From_Bands_to_Depth/Results'

# Dataset/site config (Agia Napa)
IMG_FOLDER = MAIN_FOLDER + 'agia_napa/img/s2_subset_339_431/img_{}.tif'
SFM_FOLDER = MAIN_FOLDER + 'aerial_sfm/sfm_{}.tif'
LIDAR_FOLDER = MAIN_FOLDER + 'agia_napa/depth/s2/depth_{}.tif'

# Puck Lagoon dataset/site config
#IMG_FOLDER   = MAIN_FOLDER + 'puck_lagoon/img/s2/img_{}.tif'
#SFM_FOLDER   = MAIN_FOLDER + 'aerial_sfm_Puck_Lagoon/sfm_{}.tif'
#LIDAR_FOLDER = MAIN_FOLDER + 'puck_lagoon/depth/s2/depth_{}.tif'

# Model config
from bathymetry.swin_bathyunet import UNetWithAttention
MODEL_WEIGHTS   = os.path.join(MAIN_FOLDER, 'epoch_folder_agia_napa_withs2_initial', 'model_final_initial')
LAST_CONV_HINT  = 'decoder'   # heuristic substring to choose last conv
DEVICE          = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Experiment config
KEEP_PERCENTS = [20, 30, 50]       # retention levels (% of pixels kept)
MAX_TILES     = 20                  # None for all tiles found
SAVE_DIR      = os.path.join(Main_Folder2, 'epoch_folder_agia_napa_withs2_initial_AN', 'acamr_results')
os.makedirs(SAVE_DIR, exist_ok=True)

# Depth normalization (meters, positive magnitude)
# If your GT is negative-down, _depth_to_unit will detect and convert to [0,1] by magnitude.
norm_param_depth = -14.556 # Agia Napa and -5 for puck lagoon or change accroding to your dataset
MAX_DEPTH = abs(float(norm_param_depth))

# Pad for valid conv windows (match your net’s receptive field if needed)
pad_size = 16
# ========================================


# ----------------------------
# Utility / I/O helpers
# ----------------------------
def _depth_to_unit(arr, max_depth):
    """
    Convert a raw depth raster (may be negative-down or positive-down)
    into [0,1] by magnitude, with 0 = 0 m, 1 = max_depth.
    Non-water or invalid regions should be 0 in inputs; they remain 0 here.
    """
    a = arr.astype('float32', copy=False)
    out = np.zeros_like(a, dtype='float32')
    nz = (a != 0)
    if not np.any(nz):
        return out
    med = np.nanmedian(a[nz])
    if med >= 0:
        # Treat positive as depth magnitude -> flip to negative for uni-handling
        valid = (a > 0) & (a <= 1.5 * max_depth); a = -a
    else:
        valid = (a < 0) & (a >= -1.5 * max_depth)
    out[valid] = (-a[valid]) / float(max_depth)
    return np.clip(out, 0, 1, out=out)

def read_s2_align_to_sfm(id_):
    with rasterio.open(IMG_FOLDER.format(id_)) as src:
        x = src.read().astype('float32')  # (C,H,W)
    x = np.clip(x / 10000.0, 0.0, 1.0)    # scale S2 DN -> [0,1]
    sfm = skio.imread(SFM_FOLDER.format(id_)).astype('float32')  # just for shape reference
    Ht, Wt = sfm.shape
    sy, sx = Ht / x.shape[1], Wt / x.shape[2]
    if (abs(sy - 1.0) > 1e-6) or (abs(sx - 1.0) > 1e-6):
        x = ndi.zoom(x, (1, sy, sx), order=1)
    return x  # (C,Ht,Wt)

def read_lidar_unit(id_):
    gt_raw = skio.imread(LIDAR_FOLDER.format(id_)).astype('float32')
    return _depth_to_unit(gt_raw, MAX_DEPTH)

def rmse_on_mask(pred_norm, gt_norm, mask):
    m = mask & np.isfinite(pred_norm) & np.isfinite(gt_norm)
    if not np.any(m): return None
    diff = pred_norm[m] - gt_norm[m]
    return float(np.sqrt(np.mean(diff * diff))) * MAX_DEPTH  # meters

def forward_with_pad(model, x_chw):
    # x_chw: (C,H,W) in [0,1]
    x_pad = np.pad(x_chw, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
    t = torch.from_numpy(x_pad[None, ...]).to(DEVICE).float()
    with torch.no_grad():
        y = model.eval()(t).squeeze().detach().cpu().numpy()
    return y[pad_size:-pad_size, pad_size:-pad_size]  # (H,W) in [0,1]


# ----------------------------
# A-CAM-R hooks and conv finder
# ----------------------------
def find_last_conv2d(model, hint=''):
    last = None; last_name = None
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if (hint == '') or (hint.lower() in name.lower()):
                last = m; last_name = name
    if last is None:
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                last = m; last_name = name
    return last, last_name

_ACT = {'feat': None}
def _save_activation_hook(module, inp, out):
    _ACT['feat'] = out.detach()

def _make_ablation_hook(channel_to_zero):
    def _hook(module, inp, out):
        out = out.clone()
        out[:, channel_to_zero, :, :] = 0.0
        return out
    return _hook


# ----------------------------
# Feature engineering + summaries
# ----------------------------
def _safe_pctile(a, q):
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float('nan')

def compute_feature_maps(x_chw, pred_norm, gt_norm):
    """
    x_chw: (C,H,W) in [0,1]; pred_norm, gt_norm: (H,W) in [0,1]
    Returns dict of feature maps aligned to x.
    Band assumptions: B2,B3,B4,NIR ~ channels [0,1,2,3] if available.
    """
    C, H, W = x_chw.shape
    B2 = x_chw[0] if C >= 1 else None
    B3 = x_chw[1] if C >= 2 else None
    B4 = x_chw[2] if C >= 3 else None
    B8 = x_chw[3] if C >= 4 else None

    def _ratio(a,b):
        if (a is None) or (b is None): return None
        r = a / (b + 1e-6)
        return np.clip(r, 0, 5)

    r_B2B3 = _ratio(B2, B3) if (B2 is not None and B3 is not None) else None
    r_B3B4 = _ratio(B3, B4) if (B3 is not None and B4 is not None) else None

    NDWI = None
    if (B3 is not None) and (B8 is not None):
        NDWI = (B3 - B8) / (B3 + B8 + 1e-6)
        NDWI = np.clip(NDWI, -1, 1)

    NDVI_like = None
    if (B8 is not None) and (B4 is not None):
        NDVI_like = (B8 - B4) / (B8 + B4 + 1e-6)
        NDVI_like = np.clip(NDVI_like, -1, 1)

    VIS = np.clip(0.3333*( (B2 if B2 is not None else 0) +
                           (B3 if B3 is not None else 0) +
                           (B4 if B4 is not None else 0) ), 0, 1) \
          if (B2 is not None and B3 is not None and B4 is not None) \
          else np.clip(np.nanmean(x_chw, axis=0), 0, 1)

    k = 7
    mu  = uniform_filter(VIS, size=k)
    mu2 = uniform_filter(VIS*VIS, size=k)
    local_var = np.clip(mu2 - mu*mu, 0, None)

    grad = sobel(VIS)
    lap  = laplace(gaussian_filter(VIS, sigma=1))
    lap_var = uniform_filter(lap*lap, size=5)
    try:
        edges = canny(img_as_ubyte(VIS), sigma=1.2)
    except Exception:
        edges = grad > np.percentile(grad[np.isfinite(grad)], 90.0)

    def _grad_mag(a):
        gy, gx = np.gradient(a.astype('float32'))
        return np.sqrt(gx*gx + gy*gy)

    slope_gt = _grad_mag(gt_norm) if gt_norm is not None else None
    slope_pred = _grad_mag(pred_norm) if pred_norm is not None else None

    dist_to_shore = None
    if NDWI is not None:
        from scipy.ndimage import distance_transform_edt
        water = NDWI > 0.05
        dist_to_shore = distance_transform_edt(water)

    feats = {
        'VIS_brightness': VIS,
        'NDWI': NDWI,
        'NDVI_like': NDVI_like,
        'ratio_B2_B3': r_B2B3,
        'ratio_B3_B4': r_B3B4,
        'local_var': local_var,
        'grad_VIS': grad,
        'lap_var': lap_var,
        'edges': edges.astype('float32'),
        'slope_gt': slope_gt,
        'slope_pred': slope_pred,
        'dist_to_shore': dist_to_shore
    }
    return feats

def summarize_over_mask(feats, saliency, keep_mask):
    out = {}
    for name, M in feats.items():
        if M is None:
            out[name] = {'mean': None, 'p90': None, 'corr_s': None}
            continue
        K = keep_mask & np.isfinite(M)
        if not np.any(K):
            out[name] = {'mean': None, 'p90': None, 'corr_s': None}
            continue
        vals = M[K]
        meanv = float(np.nanmean(vals))
        p90   = _safe_pctile(vals, 90.0)
        Sk = saliency[K]
        X = (vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-6)
        Y = (Sk   - np.nanmean(Sk))   / (np.nanstd(Sk) + 1e-6)
        corr = float(np.clip(np.nanmean(X*Y), -1, 1))
        out[name] = {'mean': meanv, 'p90': p90, 'corr_s': corr}
    return out

def tag_region(feat_summ):
    tags = []
    v = lambda k, f: (feat_summ.get(k) or {}).get(f, None)

    vis_p90   = v('VIS_brightness','p90')
    var_mean  = v('local_var','mean')
    grad_mean = v('grad_VIS','mean')
    ndwi_mean = v('NDWI','mean')
    ndvi_mean = v('NDVI_like','mean')
    r23_mean  = v('ratio_B2_B3','mean')
    r34_mean  = v('ratio_B3_B4','mean')
    shore_mean= v('dist_to_shore','mean')
    slope_mean= v('slope_gt','mean') if v('slope_gt','mean') is not None else v('slope_pred','mean')

    # Breakers / foam: bright + textured + edges, near shore
    if (vis_p90 is not None and var_mean is not None and grad_mean is not None and shore_mean is not None):
        if (vis_p90 > 0.65 and var_mean > 0.003 and grad_mean > 0.06 and shore_mean < 60):
            tags.append('breakers/foam')

    # Glint: very bright + high local variance, far from shore
    if (vis_p90 is not None and var_mean is not None and shore_mean is not None):
        if (vis_p90 > 0.7 and var_mean > 0.004 and shore_mean >= 60):
            tags.append('glint')

    # Sandbar / substrate edge: strong gradients or slope in shallow water
    if (grad_mean is not None and slope_mean is not None):
        if (grad_mean > 0.07 or slope_mean > 0.03):
            tags.append('sandbar/edge')

    # Vegetation / land leakage
    if (ndvi_mean is not None and ndwi_mean is not None):
        if (ndvi_mean > 0.1 and ndwi_mean < 0.0):
            tags.append('veg/land-leak')

    # Clear shallow water cue
    if (r23_mean is not None and r23_mean > 0.9):
        tags.append('clear-shallow (B2/B3 high)')

    # Turbid or red-biased substrate cue
    if (r34_mean is not None and r34_mean < 0.7):
        tags.append('turbid/red-edge cue')

    return sorted(list(set(tags)))


# ----------------------------
# Main
# ----------------------------
def main():
    # Build tile list
    img_paths = sorted(glob.glob(IMG_FOLDER.replace('{}','*')))
    tile_ids = []
    for path in img_paths:
        bid = os.path.splitext(os.path.basename(path))[0]
        tid = bid.split('_')[-1] if '_' in bid else bid.replace('img','')
        if (os.path.isfile(IMG_FOLDER.format(tid)) and
            os.path.isfile(SFM_FOLDER.format(tid)) and
            os.path.isfile(LIDAR_FOLDER.format(tid))):
            tile_ids.append(tid)
    if MAX_TILES:
        tile_ids = tile_ids[:MAX_TILES]
    print(f"Tiles to run: {len(tile_ids)}")
    assert len(tile_ids) > 0, "No valid tiles found."

    # --- Depth error binning setup (global over all tiles) ---
    NBINS = 10  # adjust for finer/coarser depth resolution
    bin_edges   = np.linspace(0.0, MAX_DEPTH, NBINS + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    agg_bins = {
        'count':    np.zeros(NBINS, dtype=np.int64),
        'mae_sum':  np.zeros(NBINS, dtype=np.float64),
        'mse_sum':  np.zeros(NBINS, dtype=np.float64),
        'bias_sum': np.zeros(NBINS, dtype=np.float64),  # (pred - gt)
    }

    # Determine input channels
    with rasterio.open(IMG_FOLDER.format(tile_ids[0])) as src:
        C = src.count
    print(f"Detected input channels (C): {C}")

    # Build + load model
    net = UNetWithAttention(in_channels=C, out_channels=1)
    state = torch.load(MODEL_WEIGHTS, map_location='cpu')
    for k in list(state.keys()):
        if 'pos_embed' in k:
            state.pop(k)
    net.to(DEVICE)
    _ = net.load_state_dict(state, strict=False)
    net.eval()
    print("Loaded checkpoint (strict=False). Device:", DEVICE)

    # Find conv for A-CAM-R
    last_conv, last_name = find_last_conv2d(net, hint=LAST_CONV_HINT)
    assert last_conv is not None, "Could not locate Conv2d for A-CAM-R."
    print(f"Using last conv for A-CAM-R: {last_name}")

    # Register capture hook
    h_capture = last_conv.register_forward_hook(_save_activation_hook)

    # Run tiles
    records = []
    for tid in tqdm(tile_ids, desc="A-CAM-R"):
        try:
            x   = read_s2_align_to_sfm(tid)     # (C,H,W)
            gt  = read_lidar_unit(tid)          # (H,W) in [0,1]
            if gt.shape != x.shape[1:]:
                sy, sx = x.shape[1]/gt.shape[0], x.shape[2]/gt.shape[1]
                gt = ndi.zoom(gt, (sy, sx), order=1)
            mask = gt > 0

            # Baseline forward (hook captures activations)
            pred_full = forward_with_pad(net, x)  # (H,W) in [0,1]
            if pred_full.shape != gt.shape:
                h = min(pred_full.shape[0], gt.shape[0]); w = min(pred_full.shape[1], gt.shape[1])
                pred_full, gt, mask = pred_full[:h,:w], gt[:h,:w], mask[:h,:w]
            E_full = rmse_on_mask(pred_full, gt, mask)
            if (E_full is None) or (not np.isfinite(E_full)):
                continue

            # Features for this tile
            feats = compute_feature_maps(x, pred_full, gt)

            # Grab baseline feature maps from captured activation
            A = _ACT['feat']   # (1,K,h,w)
            assert A is not None, "Activation capture failed."
            A = A.detach().cpu()
            K, hA, wA = A.shape[1], A.shape[2], A.shape[3]

            # Remove capture hook for ablations
            h_capture.remove()

            # Channel-wise ablation importance
            weights = []
            for k in range(K):
                h_ablate = last_conv.register_forward_hook(_make_ablation_hook(k))
                pred_b = forward_with_pad(net, x)
                h_ablate.remove()
                # size reconcile
                if pred_b.shape != gt.shape:
                    hh = min(pred_b.shape[0], gt.shape[0]); ww = min(pred_b.shape[1], gt.shape[1])
                    pred_b_c = pred_b[:hh,:ww]; gt_c = gt[:hh,:ww]; mask_c = mask[:hh,:ww]
                else:
                    pred_b_c, gt_c, mask_c = pred_b, gt, mask
                E_b = rmse_on_mask(pred_b_c, gt_c, mask_c)
                if (E_b is None) or (not np.isfinite(E_b)):
                    w_k = 0.0
                else:
                    w_k = max(0.0, (E_b - E_full) / (E_full + 1e-8))
                weights.append(w_k)
            weights = torch.tensor(weights).view(1, K, 1, 1)

            # Re-register capture for next tile
            h_capture = last_conv.register_forward_hook(_save_activation_hook)

            # A-CAM-R map
            L = torch.relu((weights * A).sum(dim=1, keepdim=True))  # (1,1,h,w)
            L_up = F.interpolate(L, size=(x.shape[1], x.shape[2]), mode='bilinear', align_corners=False)[0,0].numpy()
            if np.max(L_up) > 0:
                L_up = (L_up - L_up.min()) / (L_up.max() - L_up.min() + 1e-8)

            # Visual plate (baseline)
            if x.shape[0] >= 3:
                rgb = np.stack([x[2], x[1], x[0]], axis=-1)
            else:
                rgb = np.repeat(x[0][None, ...], 3, axis=0).transpose(1,2,0)
            pred_m = pred_full * MAX_DEPTH
            gt_m   = gt * MAX_DEPTH

            # --- accumulate depth-binned errors (using positive magnitudes) ---
            depth_mag = np.abs(gt_m)                        # if your GT is negative-down, do: depth_mag = np.abs(gt_m)
            err   = np.abs(pred_m - gt_m)
            sqerr = (pred_m - gt_m) ** 2
            bias  = (pred_m - gt_m)
            valid = mask & np.isfinite(depth_mag) & np.isfinite(err)
            if np.any(valid):
                idx = np.digitize(depth_mag[valid], bin_edges) - 1
                idx = np.clip(idx, 0, len(bin_centers) - 1)
                for kbin in range(len(bin_centers)):
                    mk = (idx == kbin)
                    if np.any(mk):
                        agg_bins['count'][kbin]    += int(np.sum(mk))
                        agg_bins['mae_sum'][kbin]  += float(np.sum(err[valid][mk]))
                        agg_bins['mse_sum'][kbin]  += float(np.sum(sqerr[valid][mk]))
                        agg_bins['bias_sum'][kbin] += float(np.sum(bias[valid][mk]))

            # Save baseline visual
            fig, axs = plt.subplots(1,4, figsize=(18,5))
            axs[0].imshow(np.clip(rgb,0,1)); axs[0].set_title(f'RGB (tile {tid})'); axs[0].axis('off')
            im1 = axs[1].imshow(pred_m, cmap='viridis_r'); axs[1].set_title('Pred (m)'); plt.colorbar(im1, ax=axs[1], fraction=0.046)
            im2 = axs[2].imshow(gt_m, cmap='viridis_r');   axs[2].set_title('LiDAR (m)'); plt.colorbar(im2, ax=axs[2], fraction=0.046)
            im3 = axs[3].imshow(L_up, cmap='hot');         axs[3].set_title('A-CAM-R'); plt.colorbar(im3, ax=axs[3], fraction=0.046)
            for ax in axs: ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(SAVE_DIR, f'acamr_vis_{tid}.png'), dpi=200, bbox_inches='tight')
            plt.close()

            # Faithfulness per p%
            H, W = x.shape[1], x.shape[2]
            flat = L_up.reshape(-1)
            ranks = np.argsort(-flat)
            metrics_p = {}

            for p in KEEP_PERCENTS:
                k_keep = int(round(p/100.0 * H * W))
                keep_idx = ranks[:k_keep]
                keep_mask = np.zeros(H*W, dtype=bool); keep_mask[keep_idx] = True
                keep_mask = keep_mask.reshape(H, W)

                # Mask outside kept region (per band fill with kept-mean where possible)
                x_masked = x.copy()
                for c in range(x_masked.shape[0]):
                    band = x_masked[c]
                    validc = keep_mask & mask & np.isfinite(band) & (band > 0)
                    if np.any(validc):
                        fill_val = float(np.nanmean(band[validc]))
                    else:
                        finite = np.isfinite(band)
                        fill_val = float(np.nanmean(band[finite])) if np.any(finite) else 0.5
                    band[~keep_mask] = fill_val

                pred_masked = forward_with_pad(net, x_masked)
                if pred_masked.shape != gt.shape:
                    hh = min(pred_masked.shape[0], gt.shape[0]); ww = min(pred_masked.shape[1], gt.shape[1])
                    pred_masked = pred_masked[:hh,:ww]; gt_c = gt[:hh,:ww]; mask_c = mask[:hh,:ww]
                else:
                    gt_c, mask_c = gt, mask
                E_mask = rmse_on_mask(pred_masked, gt_c, mask_c)

                drop_pct = None; win = None
                if (E_mask is not None) and np.isfinite(E_mask):
                    drop_pct = 100.0 * max(0.0, (E_mask - E_full) / (E_full + 1e-8))
                    win = float(E_mask <= E_full)

                # Summaries and tags inside top-p% region
                feat_summ = summarize_over_mask(feats, L_up, keep_mask)
                tags = tag_region(feat_summ)

                metrics_p[p] = {
                    'E_full_m': float(E_full),
                    'E_mask_m': float(E_mask) if E_mask is not None else None,
                    'drop_pct': float(drop_pct) if drop_pct is not None else None,
                    'win': float(win) if win is not None else None,
                    'features': feat_summ,
                    'tags': tags
                }

            # Aggregate feature–saliency correlations (avg over p) for quick per-tile signal
            feat_corr_mean = {}
            for p, info in metrics_p.items():
                fs = info.get('features', {})
                for kf, vf in fs.items():
                    if vf.get('corr_s') is None:
                        continue
                    feat_corr_mean.setdefault(kf, []).append(vf['corr_s'])
            feat_corr_mean = {k: float(np.mean(vs)) for k,vs in feat_corr_mean.items() if len(vs)>0}

            # Save per-tile record
            rec = {
                'tile': tid,
                'E_full_m': float(E_full),
                'weights_mean': float(torch.tensor(weights).mean().item()),
                'K': int(K),
                'faithfulness': metrics_p,
                'feat_saliency_corr_mean': feat_corr_mean
            }
            records.append(rec)

        except Exception as e:
            print(f"[{tid}] error: {e}")

    # Write JSON
    json_path = os.path.join(SAVE_DIR, 'acamr_summary.json')
    with open(json_path, 'w') as f:
        json.dump(records, f, indent=2)
    print(f"Saved JSON: {json_path}")

    # Write CSV of feature–saliency correlations
    corr_keys = sorted({k for r in records for k in (r.get('feat_saliency_corr_mean') or {}).keys()})
    csv_path = os.path.join(SAVE_DIR, 'feature_saliency_corr_by_tile.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['tile'] + corr_keys)
        for r in records:
            row = [r['tile']] + [ (r.get('feat_saliency_corr_mean', {}).get(k, '')) for k in corr_keys ]
            w.writerow(row)
    print(f"Saved CSV:  {csv_path}")

    # Console aggregate for quick glance
    print("\n=== Faithfulness (A-CAM-R) aggregate ===")
    agg = {p:{'drop_mean':[], 'win':[]} for p in KEEP_PERCENTS}
    for r in records:
        for p in KEEP_PERCENTS:
            met = r['faithfulness'].get(p, {})
            if met.get('drop_pct') is not None:
                agg[p]['drop_mean'].append(met['drop_pct'])
            if met.get('win') is not None:
                agg[p]['win'].append(met['win'])
    for p in KEEP_PERCENTS:
        d = agg[p]['drop_mean']; w = agg[p]['win']
        d_mean = float(np.mean(d)) if len(d)>0 else float('nan')
        w_mean = float(np.mean(w)) if len(w)>0 else float('nan')
        print(f"Keep {p:>2d}%  |  Avg % drop: {d_mean:6.2f}   |   % win: {100*w_mean:6.2f}   (n={len(d)})")

    # --- Finalize depth-binned stats (global over all tiles) ---
    cnt  = agg_bins['count'].astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mae  = np.where(cnt > 0, agg_bins['mae_sum'] / cnt, np.nan)
        rmse = np.where(cnt > 0, np.sqrt(agg_bins['mse_sum'] / cnt), np.nan)
        bias = np.where(cnt > 0, agg_bins['bias_sum'] / cnt, np.nan)  # mean (pred - gt)

    # Save depth-binned CSV
    bin_csv = os.path.join(SAVE_DIR, 'depth_error_by_bin.csv')
    with open(bin_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['bin_left_m','bin_right_m','bin_center_m','count','MAE_m','RMSE_m','Bias_m'])
        for i in range(len(bin_centers)):
            w.writerow([bin_edges[i], bin_edges[i+1], bin_centers[i],
                        int(cnt[i]),
                        float(mae[i]) if np.isfinite(mae[i]) else '',
                        float(rmse[i]) if np.isfinite(rmse[i]) else '',
                        float(bias[i]) if np.isfinite(bias[i]) else ''])
    print(f"Saved depth-binned CSV: {bin_csv}")

    # Plot 1: RMSE & MAE vs depth bin + counts
    try:
        fig, ax1 = plt.subplots(figsize=(8,5))
        ax1.plot(bin_centers, mae,  marker='s', label='MAE (m)')
        ax1.set_xlabel('Depth (m)')
        ax1.set_ylabel('Error (m)')
        ax1.set_title('Depth-binned error (lower is better)')
        ax1.grid(True, linestyle=':')
        ax1.legend(loc='upper left')

        ax2 = ax1.twinx()
        ax2.bar(bin_centers, cnt, width=(bin_edges[1]-bin_edges[0])*0.85, alpha=0.3)
        ax2.set_ylabel('Pixel count')

        plt.tight_layout()
        plot_path = os.path.join(SAVE_DIR, 'depth_error_by_bin.png')
        plt.savefig(plot_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved depth-binned plot: {plot_path}")
    except Exception as e:
        print(f"(Could not render depth-binned plot: {e})")

    # Plot 2: Bias vs depth bin (positive = over-predicts depth)
    try:
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(bin_centers, bias, marker='^')
        ax.axhline(0, linestyle='--')
        ax.set_xlabel('Depth (m)')
        ax.set_ylabel('Mean error (m)  [pred - gt]')
        ax.set_title('Depth-binned bias (sign shows over/under prediction)')
        ax.grid(True, linestyle=':')
        plt.tight_layout()
        bias_path = os.path.join(SAVE_DIR, 'depth_bias_by_bin.png')
        plt.savefig(bias_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved depth-bias plot: {bias_path}")
    except Exception as e:
        print(f"(Could not render depth-bias plot: {e})")

    print(f"\nSaved figures & summaries to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
'''

# Script to run on sample images

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-shot runner:
A-CAM-R for Swin-BathyUNet + Faithfulness + Feature Diagnostics + CSV/JSON export
+ Depth-binned error statistics & plots

This version runs ONLY on tiles: 349, 359, 377
and saves outputs into a new folder: acamr_results_sample3
"""

import os, sys, glob, json, math, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import rasterio
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from skimage import io as skio
from skimage.filters import sobel, laplace
from skimage.feature import canny
from skimage.util import img_as_ubyte
from scipy.ndimage import gaussian_filter, uniform_filter
from tqdm.auto import tqdm
from pathlib import Path

import os, sys
from pathlib import Path
import torch

# ============== Robust User Config ==============
# User can set either:
#   FOLDER = "From_Bands_to_Depth"          (relative)
#   FOLDER = "/abs/path/From_Bands_to_Depth" (absolute)
FOLDER = "From_Bands_to_Depth"

HERE = Path(__file__).resolve()

# If you run src/CAM.py, repo root is typically one level above src/
DEFAULT_ROOT = HERE.parents[1]   # .../From_Bands_to_Depth
# (If your layout differs, adjust parents[k])

ROOT = Path(os.getenv("BANDS2DEPTH_ROOT", FOLDER)).expanduser()
if not ROOT.is_absolute():
    # Anchor relative paths to the *repo root*, not cwd
    # If FOLDER is just "From_Bands_to_Depth", we interpret it as:
    #   DEFAULT_ROOT if DEFAULT_ROOT.name == "From_Bands_to_Depth"
    # otherwise: DEFAULT_ROOT / FOLDER
    if DEFAULT_ROOT.name == ROOT.name:
        ROOT = DEFAULT_ROOT
    else:
        ROOT = (DEFAULT_ROOT / ROOT).resolve()
else:
    ROOT = ROOT.resolve()

# Ensure imports work
sys.path.insert(0, str(ROOT))

MAIN_FOLDER  = ROOT
Main_Folder2 = ROOT / "Results"
SAMPLE_DIR = ROOT / "sample_images"
# Tiles to run (ONLY these three)
TILES_TO_RUN = ["349", "359", "377"]

# Dataset/site config (Agia Napa)
IMG_FOLDER   = str(SAMPLE_DIR / "img_{}.tif")
SFM_FOLDER   = str(SAMPLE_DIR / "sfm_{}.tif")
LIDAR_FOLDER = str(SAMPLE_DIR / "depth_{}.tif")

# Model config
from bathymetry.swin_bathyunet import UNetWithAttention
MODEL_WEIGHTS  = ROOT / "model_final"
LAST_CONV_HINT = "decoder"
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Experiment config
KEEP_PERCENTS = [20, 30, 50]
MAX_TILES     = None
SAVE_DIR      = Main_Folder2 / "acamr_results_sample"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Fail-fast checks (so you don't get the empty-tiles surprise)
if not SAMPLE_DIR.exists():
    raise FileNotFoundError(f"SAMPLE_DIR not found: {SAMPLE_DIR}\nResolved ROOT={ROOT}")
if not MODEL_WEIGHTS.exists():
    raise FileNotFoundError(f"MODEL_WEIGHTS not found: {MODEL_WEIGHTS}\nResolved ROOT={ROOT}")

print("Resolved ROOT:", ROOT)
print("Resolved SAMPLE_DIR:", SAMPLE_DIR)


# Depth normalization (meters, positive magnitude)
norm_param_depth = -14.556  # Agia Napa
MAX_DEPTH = abs(float(norm_param_depth))

# Pad for valid conv windows
pad_size = 16
# ========================================


# ----------------------------
# Utility / I/O helpers
# ----------------------------
def _depth_to_unit(arr, max_depth):
    a = arr.astype('float32', copy=False)
    out = np.zeros_like(a, dtype='float32')
    nz = (a != 0)
    if not np.any(nz):
        return out
    med = np.nanmedian(a[nz])
    if med >= 0:
        valid = (a > 0) & (a <= 1.5 * max_depth); a = -a
    else:
        valid = (a < 0) & (a >= -1.5 * max_depth)
    out[valid] = (-a[valid]) / float(max_depth)
    return np.clip(out, 0, 1, out=out)

def read_s2_align_to_sfm(id_):
    with rasterio.open(IMG_FOLDER.format(id_)) as src:
        x = src.read().astype('float32')  # (C,H,W)
    x = np.clip(x / 10000.0, 0.0, 1.0)
    sfm = skio.imread(SFM_FOLDER.format(id_)).astype('float32')
    Ht, Wt = sfm.shape
    sy, sx = Ht / x.shape[1], Wt / x.shape[2]
    if (abs(sy - 1.0) > 1e-6) or (abs(sx - 1.0) > 1e-6):
        x = ndi.zoom(x, (1, sy, sx), order=1)
    return x

def read_lidar_unit(id_):
    gt_raw = skio.imread(LIDAR_FOLDER.format(id_)).astype('float32')
    return _depth_to_unit(gt_raw, MAX_DEPTH)

def rmse_on_mask(pred_norm, gt_norm, mask):
    m = mask & np.isfinite(pred_norm) & np.isfinite(gt_norm)
    if not np.any(m):
        return None
    diff = pred_norm[m] - gt_norm[m]
    return float(np.sqrt(np.mean(diff * diff))) * MAX_DEPTH

def forward_with_pad(model, x_chw):
    x_pad = np.pad(x_chw, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
    t = torch.from_numpy(x_pad[None, ...]).to(DEVICE).float()
    with torch.no_grad():
        y = model.eval()(t).squeeze().detach().cpu().numpy()
    return y[pad_size:-pad_size, pad_size:-pad_size]


# ----------------------------
# A-CAM-R hooks and conv finder
# ----------------------------
def find_last_conv2d(model, hint=''):
    last = None; last_name = None
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            if (hint == '') or (hint.lower() in name.lower()):
                last = m; last_name = name
    if last is None:
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                last = m; last_name = name
    return last, last_name

_ACT = {'feat': None}
def _save_activation_hook(module, inp, out):
    _ACT['feat'] = out.detach()

def _make_ablation_hook(channel_to_zero):
    def _hook(module, inp, out):
        out = out.clone()
        out[:, channel_to_zero, :, :] = 0.0
        return out
    return _hook


# ----------------------------
# Feature engineering + summaries
# ----------------------------
def _safe_pctile(a, q):
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float('nan')

def compute_feature_maps(x_chw, pred_norm, gt_norm):
    C, H, W = x_chw.shape
    B2 = x_chw[0] if C >= 1 else None
    B3 = x_chw[1] if C >= 2 else None
    B4 = x_chw[2] if C >= 3 else None
    B8 = x_chw[3] if C >= 4 else None

    def _ratio(a,b):
        if (a is None) or (b is None):
            return None
        r = a / (b + 1e-6)
        return np.clip(r, 0, 5)

    r_B2B3 = _ratio(B2, B3) if (B2 is not None and B3 is not None) else None
    r_B3B4 = _ratio(B3, B4) if (B3 is not None and B4 is not None) else None

    NDWI = None
    if (B3 is not None) and (B8 is not None):
        NDWI = (B3 - B8) / (B3 + B8 + 1e-6)
        NDWI = np.clip(NDWI, -1, 1)

    NDVI_like = None
    if (B8 is not None) and (B4 is not None):
        NDVI_like = (B8 - B4) / (B8 + B4 + 1e-6)
        NDVI_like = np.clip(NDVI_like, -1, 1)

    VIS = np.clip(0.3333 * (
        (B2 if B2 is not None else 0) +
        (B3 if B3 is not None else 0) +
        (B4 if B4 is not None else 0)
    ), 0, 1) if (B2 is not None and B3 is not None and B4 is not None) \
      else np.clip(np.nanmean(x_chw, axis=0), 0, 1)

    k = 7
    mu  = uniform_filter(VIS, size=k)
    mu2 = uniform_filter(VIS*VIS, size=k)
    local_var = np.clip(mu2 - mu*mu, 0, None)

    grad = sobel(VIS)
    lap  = laplace(gaussian_filter(VIS, sigma=1))
    lap_var = uniform_filter(lap*lap, size=5)
    try:
        edges = canny(img_as_ubyte(VIS), sigma=1.2)
    except Exception:
        edges = grad > np.percentile(grad[np.isfinite(grad)], 90.0)

    def _grad_mag(a):
        gy, gx = np.gradient(a.astype('float32'))
        return np.sqrt(gx*gx + gy*gx)

    slope_gt = _grad_mag(gt_norm) if gt_norm is not None else None
    slope_pred = _grad_mag(pred_norm) if pred_norm is not None else None

    dist_to_shore = None
    if NDWI is not None:
        from scipy.ndimage import distance_transform_edt
        water = NDWI > 0.05
        dist_to_shore = distance_transform_edt(water)

    feats = {
        'VIS_brightness': VIS,
        'NDWI': NDWI,
        'NDVI_like': NDVI_like,
        'ratio_B2_B3': r_B2B3,
        'ratio_B3_B4': r_B3B4,
        'local_var': local_var,
        'grad_VIS': grad,
        'lap_var': lap_var,
        'edges': edges.astype('float32'),
        'slope_gt': slope_gt,
        'slope_pred': slope_pred,
        'dist_to_shore': dist_to_shore
    }
    return feats

def summarize_over_mask(feats, saliency, keep_mask):
    out = {}
    for name, M in feats.items():
        if M is None:
            out[name] = {'mean': None, 'p90': None, 'corr_s': None}
            continue
        K = keep_mask & np.isfinite(M)
        if not np.any(K):
            out[name] = {'mean': None, 'p90': None, 'corr_s': None}
            continue
        vals = M[K]
        meanv = float(np.nanmean(vals))
        p90   = _safe_pctile(vals, 90.0)
        Sk = saliency[K]
        X = (vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-6)
        Y = (Sk   - np.nanmean(Sk))   / (np.nanstd(Sk) + 1e-6)
        corr = float(np.clip(np.nanmean(X*Y), -1, 1))
        out[name] = {'mean': meanv, 'p90': p90, 'corr_s': corr}
    return out

def tag_region(feat_summ):
    tags = []
    v = lambda k, f: (feat_summ.get(k) or {}).get(f, None)

    vis_p90   = v('VIS_brightness','p90')
    var_mean  = v('local_var','mean')
    grad_mean = v('grad_VIS','mean')
    ndwi_mean = v('NDWI','mean')
    ndvi_mean = v('NDVI_like','mean')
    r23_mean  = v('ratio_B2_B3','mean')
    r34_mean  = v('ratio_B3_B4','mean')
    shore_mean= v('dist_to_shore','mean')
    slope_mean= v('slope_gt','mean') if v('slope_gt','mean') is not None else v('slope_pred','mean')

    if (vis_p90 is not None and var_mean is not None and grad_mean is not None and shore_mean is not None):
        if (vis_p90 > 0.65 and var_mean > 0.003 and grad_mean > 0.06 and shore_mean < 60):
            tags.append('breakers/foam')

    if (vis_p90 is not None and var_mean is not None and shore_mean is not None):
        if (vis_p90 > 0.7 and var_mean > 0.004 and shore_mean >= 60):
            tags.append('glint')

    if (grad_mean is not None and slope_mean is not None):
        if (grad_mean > 0.07 or slope_mean > 0.03):
            tags.append('sandbar/edge')

    if (ndvi_mean is not None and ndwi_mean is not None):
        if (ndvi_mean > 0.1 and ndwi_mean < 0.0):
            tags.append('veg/land-leak')

    if (r23_mean is not None and r23_mean > 0.9):
        tags.append('clear-shallow (B2/B3 high)')

    if (r34_mean is not None and r34_mean < 0.7):
        tags.append('turbid/red-edge cue')

    return sorted(list(set(tags)))


# ----------------------------
# Main
# ----------------------------
def main():
    # Build tile list ONLY from TILES_TO_RUN
    tile_ids = []
    for tid in TILES_TO_RUN:
        if (os.path.isfile(IMG_FOLDER.format(tid)) and
            os.path.isfile(SFM_FOLDER.format(tid)) and
            os.path.isfile(LIDAR_FOLDER.format(tid))):
            tile_ids.append(tid)

    print(f"Tiles to run (subset): {tile_ids}")
    assert len(tile_ids) > 0, "No valid tiles found in TILES_TO_RUN."

    # --- Depth error binning setup (global over all tiles) ---
    NBINS = 10
    bin_edges   = np.linspace(0.0, MAX_DEPTH, NBINS + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    agg_bins = {
        'count':    np.zeros(NBINS, dtype=np.int64),
        'mae_sum':  np.zeros(NBINS, dtype=np.float64),
        'mse_sum':  np.zeros(NBINS, dtype=np.float64),
        'bias_sum': np.zeros(NBINS, dtype=np.float64),
    }

    # Determine input channels from first valid tile
    with rasterio.open(IMG_FOLDER.format(tile_ids[0])) as src:
        C = src.count
    print(f"Detected input channels (C): {C}")

    # Build + load model
    net = UNetWithAttention(in_channels=C, out_channels=1)
    state = torch.load(MODEL_WEIGHTS, map_location='cpu')
    for k in list(state.keys()):
        if 'pos_embed' in k:
            state.pop(k)
    net.to(DEVICE)
    _ = net.load_state_dict(state, strict=False)
    net.eval()
    print("Loaded checkpoint (strict=False). Device:", DEVICE)

    # Find conv for A-CAM-R
    last_conv, last_name = find_last_conv2d(net, hint=LAST_CONV_HINT)
    assert last_conv is not None, "Could not locate Conv2d for A-CAM-R."
    print(f"Using last conv for A-CAM-R: {last_name}")

    # Register capture hook
    h_capture = last_conv.register_forward_hook(_save_activation_hook)

    records = []
    for tid in tqdm(tile_ids, desc="A-CAM-R (subset)"):
        try:
            x  = read_s2_align_to_sfm(tid)
            gt = read_lidar_unit(tid)
            if gt.shape != x.shape[1:]:
                sy, sx = x.shape[1]/gt.shape[0], x.shape[2]/gt.shape[1]
                gt = ndi.zoom(gt, (sy, sx), order=1)
            mask = gt > 0

            # Baseline forward
            pred_full = forward_with_pad(net, x)
            if pred_full.shape != gt.shape:
                h = min(pred_full.shape[0], gt.shape[0])
                w = min(pred_full.shape[1], gt.shape[1])
                pred_full, gt, mask = pred_full[:h,:w], gt[:h,:w], mask[:h,:w]
            E_full = rmse_on_mask(pred_full, gt, mask)
            if (E_full is None) or (not np.isfinite(E_full)):
                continue

            feats = compute_feature_maps(x, pred_full, gt)

            # Activations
            A = _ACT['feat']
            assert A is not None, "Activation capture failed."
            A = A.detach().cpu()
            K, hA, wA = A.shape[1], A.shape[2], A.shape[3]

            # Remove capture hook for ablations
            h_capture.remove()

            # Channel-wise ablation importance
            weights = []
            for k in range(K):
                h_ablate = last_conv.register_forward_hook(_make_ablation_hook(k))
                pred_b = forward_with_pad(net, x)
                h_ablate.remove()
                if pred_b.shape != gt.shape:
                    hh = min(pred_b.shape[0], gt.shape[0])
                    ww = min(pred_b.shape[1], gt.shape[1])
                    pred_b_c = pred_b[:hh,:ww]; gt_c = gt[:hh,:ww]; mask_c = mask[:hh,:ww]
                else:
                    pred_b_c, gt_c, mask_c = pred_b, gt, mask
                E_b = rmse_on_mask(pred_b_c, gt_c, mask_c)
                if (E_b is None) or (not np.isfinite(E_b)):
                    w_k = 0.0
                else:
                    w_k = max(0.0, (E_b - E_full) / (E_full + 1e-8))
                weights.append(w_k)
            weights = torch.tensor(weights).view(1, K, 1, 1)

            # Re-register capture for next tile
            h_capture = last_conv.register_forward_hook(_save_activation_hook)

            # A-CAM-R map
            L = torch.relu((weights * A).sum(dim=1, keepdim=True))
            L_up = F.interpolate(L, size=(x.shape[1], x.shape[2]), mode='bilinear',
                                 align_corners=False)[0,0].numpy()
            if np.max(L_up) > 0:
                L_up = (L_up - L_up.min()) / (L_up.max() - L_up.min() + 1e-8)

            # Visuals
            if x.shape[0] >= 3:
                rgb = np.stack([x[2], x[1], x[0]], axis=-1)
            else:
                rgb = np.repeat(x[0][None, ...], 3, axis=0).transpose(1,2,0)
            pred_m = pred_full * MAX_DEPTH
            gt_m   = gt * MAX_DEPTH

            # Depth-binned stats
            depth_mag = np.abs(gt_m)
            err   = np.abs(pred_m - gt_m)
            sqerr = (pred_m - gt_m) ** 2
            bias  = (pred_m - gt_m)
            valid = mask & np.isfinite(depth_mag) & np.isfinite(err)
            if np.any(valid):
                idx = np.digitize(depth_mag[valid], bin_edges) - 1
                idx = np.clip(idx, 0, len(bin_centers) - 1)
                for kbin in range(len(bin_centers)):
                    mk = (idx == kbin)
                    if np.any(mk):
                        agg_bins['count'][kbin]    += int(np.sum(mk))
                        agg_bins['mae_sum'][kbin]  += float(np.sum(err[valid][mk]))
                        agg_bins['mse_sum'][kbin]  += float(np.sum(sqerr[valid][mk]))
                        agg_bins['bias_sum'][kbin] += float(np.sum(bias[valid][mk]))

            # Save baseline visual
            fig, axs = plt.subplots(1,4, figsize=(18,5))
            axs[0].imshow(np.clip(rgb,0,1)); axs[0].set_title(f'RGB (tile {tid})'); axs[0].axis('off')
            im1 = axs[1].imshow(pred_m, cmap='viridis_r'); axs[1].set_title('Pred (m)'); plt.colorbar(im1, ax=axs[1], fraction=0.046)
            im2 = axs[2].imshow(gt_m,   cmap='viridis_r'); axs[2].set_title('LiDAR (m)'); plt.colorbar(im2, ax=axs[2], fraction=0.046)
            im3 = axs[3].imshow(L_up,   cmap='hot');       axs[3].set_title('A-CAM-R');  plt.colorbar(im3, ax=axs[3], fraction=0.046)
            for ax in axs: ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(SAVE_DIR, f'acamr_vis_{tid}.png'), dpi=200, bbox_inches='tight')
            plt.close()

            # Faithfulness
            H, W = x.shape[1], x.shape[2]
            flat = L_up.reshape(-1)
            ranks = np.argsort(-flat)
            metrics_p = {}

            for p in KEEP_PERCENTS:
                k_keep = int(round(p/100.0 * H * W))
                keep_idx = ranks[:k_keep]
                keep_mask = np.zeros(H*W, dtype=bool); keep_mask[keep_idx] = True
                keep_mask = keep_mask.reshape(H, W)

                x_masked = x.copy()
                for c in range(x_masked.shape[0]):
                    band = x_masked[c]
                    validc = keep_mask & mask & np.isfinite(band) & (band > 0)
                    if np.any(validc):
                        fill_val = float(np.nanmean(band[validc]))
                    else:
                        finite = np.isfinite(band)
                        fill_val = float(np.nanmean(band[finite])) if np.any(finite) else 0.5
                    band[~keep_mask] = fill_val

                pred_masked = forward_with_pad(net, x_masked)
                if pred_masked.shape != gt.shape:
                    hh = min(pred_masked.shape[0], gt.shape[0])
                    ww = min(pred_masked.shape[1], gt.shape[1])
                    pred_masked = pred_masked[:hh,:ww]; gt_c = gt[:hh,:ww]; mask_c = mask[:hh,:ww]
                else:
                    gt_c, mask_c = gt, mask
                E_mask = rmse_on_mask(pred_masked, gt_c, mask_c)

                drop_pct = None; win = None
                if (E_mask is not None) and np.isfinite(E_mask):
                    drop_pct = 100.0 * max(0.0, (E_mask - E_full) / (E_full + 1e-8))
                    win = float(E_mask <= E_full)

                feat_summ = summarize_over_mask(feats, L_up, keep_mask)
                tags = tag_region(feat_summ)

                metrics_p[p] = {
                    'E_full_m': float(E_full),
                    'E_mask_m': float(E_mask) if E_mask is not None else None,
                    'drop_pct': float(drop_pct) if drop_pct is not None else None,
                    'win': float(win) if win is not None else None,
                    'features': feat_summ,
                    'tags': tags
                }

            # Aggregate feature–saliency correlations
            feat_corr_mean = {}
            for p, info in metrics_p.items():
                fs = info.get('features', {})
                for kf, vf in fs.items():
                    if vf.get('corr_s') is None:
                        continue
                    feat_corr_mean.setdefault(kf, []).append(vf['corr_s'])
            feat_corr_mean = {k: float(np.mean(vs)) for k,vs in feat_corr_mean.items() if len(vs)>0}

            rec = {
                'tile': tid,
                'E_full_m': float(E_full),
                'weights_mean': float(torch.tensor(weights).mean().item()),
                'K': int(K),
                'faithfulness': metrics_p,
                'feat_saliency_corr_mean': feat_corr_mean
            }
            records.append(rec)

        except Exception as e:
            print(f"[{tid}] error: {e}")

    # Write JSON
    json_path = os.path.join(SAVE_DIR, 'acamr_summary.json')
    with open(json_path, 'w') as f:
        json.dump(records, f, indent=2)
    print(f"Saved JSON: {json_path}")

    # Write CSV of feature–saliency correlations
    corr_keys = sorted({k for r in records for k in (r.get('feat_saliency_corr_mean') or {}).keys()})
    csv_path = os.path.join(SAVE_DIR, 'feature_saliency_corr_by_tile.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['tile'] + corr_keys)
        for r in records:
            row = [r['tile']] + [ (r.get('feat_saliency_corr_mean', {}).get(k, '')) for k in corr_keys ]
            w.writerow(row)
    print(f"Saved CSV:  {csv_path}")

    # Console aggregate
    print("\n=== Faithfulness (A-CAM-R) aggregate (subset) ===")
    agg = {p:{'drop_mean':[], 'win':[]} for p in KEEP_PERCENTS}
    for r in records:
        for p in KEEP_PERCENTS:
            met = r['faithfulness'].get(p, {})
            if met.get('drop_pct') is not None:
                agg[p]['drop_mean'].append(met['drop_pct'])
            if met.get('win') is not None:
                agg[p]['win'].append(met['win'])
    for p in KEEP_PERCENTS:
        d = agg[p]['drop_mean']; w = agg[p]['win']
        d_mean = float(np.mean(d)) if len(d)>0 else float('nan')
        w_mean = float(np.mean(w)) if len(w)>0 else float('nan')
        print(f"Keep {p:>2d}%  |  Avg % drop: {d_mean:6.2f}   |   % win: {100*w_mean:6.2f}   (n={len(d)})")

    # --- Finalize depth-binned stats ---
    cnt  = agg_bins['count'].astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        mae  = np.where(cnt > 0, agg_bins['mae_sum'] / cnt, np.nan)
        rmse = np.where(cnt > 0, np.sqrt(agg_bins['mse_sum'] / cnt), np.nan)
        bias = np.where(cnt > 0, agg_bins['bias_sum'] / cnt, np.nan)

    # Save depth-binned CSV
    bin_csv = os.path.join(SAVE_DIR, 'depth_error_by_bin.csv')
    with open(bin_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['bin_left_m','bin_right_m','bin_center_m','count','MAE_m','RMSE_m','Bias_m'])
        for i in range(len(bin_centers)):
            w.writerow([bin_edges[i], bin_edges[i+1], bin_centers[i],
                        int(cnt[i]),
                        float(mae[i]) if np.isfinite(mae[i]) else '',
                        float(rmse[i]) if np.isfinite(rmse[i]) else '',
                        float(bias[i]) if np.isfinite(bias[i]) else ''])
    print(f"Saved depth-binned CSV: {bin_csv}")

    # Plot 1: RMSE & MAE vs depth bin + counts
    try:
        fig, ax1 = plt.subplots(figsize=(8,5))
        ax1.plot(bin_centers, mae,  marker='s', label='MAE (m)')
        ax1.set_xlabel('Depth (m)')
        ax1.set_ylabel('Error (m)')
        ax1.set_title('Depth-binned error (lower is better)')
        ax1.grid(True, linestyle=':')
        ax1.legend(loc='upper left')

        ax2 = ax1.twinx()
        ax2.bar(bin_centers, cnt, width=(bin_edges[1]-bin_edges[0])*0.85, alpha=0.3)
        ax2.set_ylabel('Pixel count')

        plt.tight_layout()
        plot_path = os.path.join(SAVE_DIR, 'depth_error_by_bin.png')
        plt.savefig(plot_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved depth-binned plot: {plot_path}")
    except Exception as e:
        print(f"(Could not render depth-binned plot: {e})")

    # Plot 2: Bias vs depth bin (positive = over-predicts depth)
    try:
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(bin_centers, bias, marker='^')
        ax.axhline(0, linestyle='--')
        ax.set_xlabel('Depth (m)')
        ax.set_ylabel('Mean error (m)  [pred - gt]')
        ax.set_title('Depth-binned bias (sign shows over/under prediction)')
        ax.grid(True, linestyle=':')
        plt.tight_layout()
        bias_path = os.path.join(SAVE_DIR, 'depth_bias_by_bin.png')
        plt.savefig(bias_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved depth-bias plot: {bias_path}")
    except Exception as e:
        print(f"(Could not render depth-bias plot: {e})")

    print(f"\nSaved figures & summaries to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
