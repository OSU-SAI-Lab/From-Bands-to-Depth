# bathymetry/analysis_feature_importance.py
import os
import numpy as np
import rasterio
import scipy.ndimage
import torch
from tqdm import tqdm

def _depth_to_unit(arr, max_depth):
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

def _read_s2_and_align(id_, IMG_FOLDER, SFM_FOLDER):
    # Read S2 (C,H,W), scale to [0,1], then resize to SfM (Ht,Wt)
    with rasterio.open(IMG_FOLDER.format(id_)) as src:
        x = src.read().astype('float32')  # (C,H,W)
    x = np.clip(x / 10000.0, 0.0, 1.0)
    # Align to SfM size
    import skimage.io as skio
    sfm = skio.imread(SFM_FOLDER.format(id_)).astype('float32')
    Ht, Wt = sfm.shape
    sy = Ht / x.shape[1]
    sx = Wt / x.shape[2]
    if (sy != 1.0) or (sx != 1.0):
        x = scipy.ndimage.zoom(x, (1, sy, sx), order=1)
    return x  # (C,Ht,Wt)

def _forward_one(net, x, pad_size, device):
    # x: (C,H,W) in [0,1]
    x_pad = np.pad(x, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
    t = torch.from_numpy(x_pad[None, ...]).to(device).float()
    with torch.no_grad():
        y = net.eval()(t).squeeze().detach().cpu().numpy()
    y = y[pad_size:-pad_size, pad_size:-pad_size]  # (H,W)
    return y

def _rmse_on_mask(pred_norm, gt_norm, mask):
    # pred_norm, gt_norm in [0,1]; mask boolean
    m = mask & np.isfinite(pred_norm) & np.isfinite(gt_norm)
    n = int(m.sum())
    if n == 0:
        return None  # signals "no valid"
    diff = pred_norm[m] - gt_norm[m]
    return float(np.sqrt(np.mean(diff * diff)))

def band_importance_lobo(
    net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
    norm_param_depth=-14.556, pad_size=16, device='cpu', neutral='mean'
):
    """
    Leave-One-Band-Out importance:
      1) Baseline RMSE with all bands.
      2) For each band b, replace it with a neutral value and recompute RMSE.
      3) Importance = RMSE(without b) - RMSE(full).
    Returns dict:
      {
        'baseline_rmse': <float in meters>,
        'per_band': [(b, rmse_full_m, rmse_without_b_m, delta_m), ...]
      }
    """
    MAX_DEPTH = abs(float(norm_param_depth))

    # Accumulators for baseline
    full_diffs = []
    full_counts = 0

    # Gather per-tile per-band diffs to avoid recomputing baseline per band
    # We’ll store baseline pred and per-band preds only as needed.
    tiles_cache = []  # list of dicts per tile: { 'gt':..., 'mask':..., 'pred_full':..., 'x':... }

    print("Computing baseline predictions...")
    for id_ in tqdm(test_ids, total=len(test_ids)):
        # Read inputs aligned to SfM size
        try:
            x = _read_s2_and_align(id_, IMG_FOLDER, SFM_FOLDER)  # (C,H,W)
        except Exception as e:
            print(f"[skip {id_}] failed to read/align S2: {e}")
            continue

        C, H, W = x.shape

        # Read LiDAR GT and normalize to [0,1]; align to S2/SfM size if needed
        try:
            import skimage.io as skio
            gt_raw = skio.imread(LIDAR_FOLDER.format(id_)).astype('float32')
            gt = _depth_to_unit(gt_raw, MAX_DEPTH)  # (Hg,Wg)
        except Exception as e:
            print(f"[skip {id_}] failed to read GT: {e}")
            continue

        # Align GT to x shape if needed
        if gt.shape != (H, W):
            sy = H / gt.shape[0]
            sx = W / gt.shape[1]
            gt = scipy.ndimage.zoom(gt, (sy, sx), order=1)

        # Valid mask
        mask = (gt > 0)

        if mask.sum() == 0:
            # No valid pixels; skip this tile
            continue

        # Forward baseline
        try:
            pred_full = _forward_one(net, x, pad_size, device)  # (H,W) in [0,1]
        except Exception as e:
            print(f"[skip {id_}] forward failed: {e}")
            continue

        # Align shapes (strict)
        if pred_full.shape != gt.shape:
            h = min(pred_full.shape[0], gt.shape[0])
            w = min(pred_full.shape[1], gt.shape[1])
            pred_full = pred_full[:h, :w]
            gt = gt[:h, :w]
            mask = mask[:h, :w]

        # Accumulate baseline diffs
        m = mask & np.isfinite(pred_full)
        n = int(m.sum())
        if n == 0:
            continue
        full_diffs.append((pred_full[m] - gt[m]))
        full_counts += n

        tiles_cache.append({
            'id': id_,
            'x': x,  # (C,H,W)
            'gt': gt,
            'mask': mask,
            'pred_full': pred_full
        })

    if full_counts == 0:
        # Nothing valid → return zeros instead of NaN to make it obvious
        return {'baseline_rmse': float('nan'), 'per_band': []}

    # Baseline RMSE (normalized)
    full_residual = np.concatenate(full_diffs)
    baseline_rmse_norm = float(np.sqrt(np.mean(full_residual * full_residual)))
    baseline_rmse_m    = baseline_rmse_norm * MAX_DEPTH

    # Per-band leave-one-out
    per_band = []
    if len(tiles_cache) == 0:
        return {'baseline_rmse': baseline_rmse_m, 'per_band': []}

    C = tiles_cache[0]['x'].shape[0]
    print("Computing leave-one-band-out...")
    for b in range(C):
        diffs_b = []
        count_b = 0
        for tile in tiles_cache:
            x  = tile['x'].copy()
            gt = tile['gt']
            mask = tile['mask']

            # Choose a neutral fill for band b
            if neutral == 'mean':
                # mean over valid (x>0) within the valid GT mask; fallback to global mean or 0.5
                xb = x[b]
                valid = mask & np.isfinite(xb) & (xb > 0)
                if valid.sum() > 0:
                    fill_val = float(np.mean(xb[valid]))
                else:
                    # fallback to mean over finite pixels
                    finite = np.isfinite(xb)
                    fill_val = float(np.mean(xb[finite])) if finite.any() else 0.5
            elif neutral == 'zeros':
                fill_val = 0.0
            elif neutral == 'median':
                xb = x[b]
                valid = mask & np.isfinite(xb) & (xb > 0)
                if valid.sum() > 0:
                    fill_val = float(np.median(xb[valid]))
                else:
                    finite = np.isfinite(xb)
                    fill_val = float(np.median(xb[finite])) if finite.any() else 0.5
            else:
                fill_val = 0.5  # safe default within [0,1]

            x[b, :, :] = fill_val

            # Forward with band b removed
            try:
                pred_b = _forward_one(net, x, pad_size, device)
            except Exception as e:
                print(f"[skip id={tile['id']}, band={b}] forward failed: {e}")
                continue

            # Align shapes (defensive)
            if pred_b.shape != gt.shape:
                h = min(pred_b.shape[0], gt.shape[0])
                w = min(pred_b.shape[1], gt.shape[1])
                pred_b = pred_b[:h, :w]
                gt_b = gt[:h, :w]
                mask_b = mask[:h, :w]
            else:
                gt_b = gt
                mask_b = mask

            m = mask_b & np.isfinite(pred_b) & np.isfinite(gt_b)
            n = int(m.sum())
            if n == 0:
                continue

            diffs_b.append((pred_b[m] - gt_b[m]))
            count_b += n

        if count_b == 0:
            rmse_b_norm = float('nan')
        else:
            residual_b = np.concatenate(diffs_b)
            rmse_b_norm = float(np.sqrt(np.mean(residual_b * residual_b)))

        rmse_b_m = rmse_b_norm * MAX_DEPTH if np.isfinite(rmse_b_norm) else float('nan')
        per_band.append((b, baseline_rmse_m, rmse_b_m, (rmse_b_m - baseline_rmse_m) if np.isfinite(rmse_b_m) else float('nan')))

    return {
        'baseline_rmse': baseline_rmse_m,
        'per_band': per_band
    }
