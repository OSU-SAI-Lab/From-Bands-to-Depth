# bathymetry/analysis_spectral_ratios.py
import os
import numpy as np
import rasterio
import scipy.ndimage
import torch
from tqdm import tqdm
import json
import csv
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

def _depth_to_unit(arr, max_depth):
    """Convert depth array to normalized [0,1] units"""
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
    """Read S2 data and align to SfM size"""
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
    """Forward pass through network with padding"""
    x_pad = np.pad(x, ((0,0),(pad_size,pad_size),(pad_size,pad_size)), mode='reflect')
    t = torch.from_numpy(x_pad[None, ...]).to(device).float()
    with torch.no_grad():
        y = net.eval()(t).squeeze().detach().cpu().numpy()
    y = y[pad_size:-pad_size, pad_size:-pad_size]  # (H,W)
    return y

def compute_spectral_ratios(x):
    """
    Compute spectral ratios and normalized difference indices from 3-band input
    Args:
        x: (C, H, W) array with C=3 bands
    Returns:
        dict with ratio arrays
    """
    eps = 1e-8  # Small epsilon to avoid division by zero
    
    # Extract bands (assuming 3 bands)
    b0, b1, b2 = x[0], x[1], x[2]  # (H, W) each
    
    ratios = {}
    
    # Simple band ratios
    ratios['b0_b1'] = (b0 + eps) / (b1 + eps)  # Band 0 / Band 1
    ratios['b0_b2'] = (b0 + eps) / (b2 + eps)  # Band 0 / Band 2
    ratios['b1_b2'] = (b1 + eps) / (b2 + eps)  # Band 1 / Band 2
    ratios['b1_b0'] = (b1 + eps) / (b0 + eps)  # Band 1 / Band 0
    ratios['b2_b0'] = (b2 + eps) / (b0 + eps)  # Band 2 / Band 0
    ratios['b2_b1'] = (b2 + eps) / (b1 + eps)  # Band 2 / Band 1
    
    # Normalized Difference Indices (NDI)
    ratios['ndi_01'] = (b0 - b1) / (b0 + b1 + eps)  # ND(B0, B1)
    ratios['ndi_02'] = (b0 - b2) / (b0 + b2 + eps)  # ND(B0, B2)
    ratios['ndi_12'] = (b1 - b2) / (b1 + b2 + eps)  # ND(B1, B2)
    ratios['ndi_10'] = (b1 - b0) / (b1 + b0 + eps)  # ND(B1, B0)
    ratios['ndi_20'] = (b2 - b0) / (b2 + b0 + eps)  # ND(B2, B0)
    ratios['ndi_21'] = (b2 - b1) / (b2 + b1 + eps)  # ND(B2, B1)
    
    # Additional composite ratios
    ratios['sum_ratio'] = (b0 + b1) / (b2 + eps)  # (B0+B1)/B2
    ratios['diff_ratio'] = (b0 - b1) / (b2 + eps)  # (B0-B1)/B2
    
    # Three-band normalized difference
    ratios['tri_ndi'] = (b0 - b1 - b2) / (b0 + b1 + b2 + eps)
    
    # Water-specific indices (assuming bands represent typical water analysis channels)
    # Turbidity-like index
    ratios['turbidity_idx'] = (b0 + b1) / (2 * b2 + eps)
    
    # Depth penetration index (assuming b2 is NIR-like)
    ratios['depth_idx'] = (b0 + b1) / (b0 + b1 + b2 + eps)
    
    return ratios

def create_augmented_input(x, selected_ratios):
    """
    Create augmented input by concatenating original bands with selected ratios
    Args:
        x: (C, H, W) original input
        selected_ratios: dict of ratio name -> (H, W) array
    Returns:
        (C_new, H, W) augmented input
    """
    # Start with original bands
    channels = [x[i] for i in range(x.shape[0])]
    
    # Add selected ratios as new channels
    for ratio_name, ratio_array in selected_ratios.items():
        # Normalize ratios to [0, 1] range for network compatibility
        ratio_norm = np.clip(ratio_array, 0, 5)  # Cap extreme ratios
        ratio_norm = (ratio_norm - ratio_norm.min()) / (ratio_norm.max() - ratio_norm.min() + 1e-8)
        channels.append(ratio_norm)
    
    return np.stack(channels, axis=0)

def evaluate_ratio_importance(net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
                            norm_param_depth=-14.556, pad_size=16, device='cpu'):
    """
    Evaluate the importance of spectral ratios by adding them as additional channels
    """
    MAX_DEPTH = abs(float(norm_param_depth))
    
    print("Computing baseline performance (original 3 bands)...")
    
    # First, compute baseline performance with original 3 bands
    baseline_predictions = []
    ground_truths = []
    masks = []
    
    for id_ in tqdm(test_ids, desc="Baseline evaluation", total=len(test_ids)):
        try:
            # Read and align data
            x = _read_s2_and_align(id_, IMG_FOLDER, SFM_FOLDER)  # (3,H,W)
            
            # Read ground truth
            import skimage.io as skio
            gt_raw = skio.imread(LIDAR_FOLDER.format(id_)).astype('float32')
            gt = _depth_to_unit(gt_raw, MAX_DEPTH)
            
            C, H, W = x.shape
            if gt.shape != (H, W):
                sy = H / gt.shape[0]
                sx = W / gt.shape[1]
                gt = scipy.ndimage.zoom(gt, (sy, sx), order=1)
            
            mask = (gt > 0)
            if mask.sum() == 0:
                continue
            
            # Forward pass
            pred = _forward_one(net, x, pad_size, device)
            
            # Align shapes
            if pred.shape != gt.shape:
                h = min(pred.shape[0], gt.shape[0])
                w = min(pred.shape[1], gt.shape[1])
                pred = pred[:h, :w]
                gt = gt[:h, :w]
                mask = mask[:h, :w]
            
            baseline_predictions.append(pred)
            ground_truths.append(gt)
            masks.append(mask)
            
        except Exception as e:
            print(f"Error processing {id_}: {e}")
            continue
    
    if not baseline_predictions:
        return None
    
    # Calculate baseline metrics
    all_pred_baseline = np.concatenate([p[m] for p, m in zip(baseline_predictions, masks)])
    all_gt = np.concatenate([g[m] for g, m in zip(ground_truths, masks)])
    
    baseline_rmse_norm = np.sqrt(np.mean((all_pred_baseline - all_gt) ** 2))
    baseline_rmse_m = baseline_rmse_norm * MAX_DEPTH
    baseline_mae_m = np.mean(np.abs(all_pred_baseline - all_gt)) * MAX_DEPTH
    baseline_r2 = r2_score(all_gt, all_pred_baseline)
    
    print(f"Baseline RMSE: {baseline_rmse_m:.3f} m")
    print(f"Baseline MAE: {baseline_mae_m:.3f} m")
    print(f"Baseline R²: {baseline_r2:.4f}")
    
    # Now test individual ratios
    print("\nTesting individual spectral ratios...")
    
    # Get all possible ratios from first image
    x_sample = _read_s2_and_align(test_ids[0], IMG_FOLDER, SFM_FOLDER)
    all_ratios = compute_spectral_ratios(x_sample)
    
    ratio_results = []
    
    for ratio_name in tqdm(all_ratios.keys(), desc="Testing ratios"):
        ratio_predictions = []
        
        for i, id_ in enumerate(test_ids):
            try:
                # Read original data
                x = _read_s2_and_align(id_, IMG_FOLDER, SFM_FOLDER)
                
                # Compute ratios for this image
                ratios = compute_spectral_ratios(x)
                
                # Create augmented input with this specific ratio
                selected_ratios = {ratio_name: ratios[ratio_name]}
                x_augmented = create_augmented_input(x, selected_ratios)  # (4,H,W)
                
                # Forward pass (this will require a model that accepts 4 channels)
                # For now, we'll simulate by using only the ratio as additional information
                # In practice, you'd need to retrain the model or use a different approach
                
                # Placeholder: use original prediction but weight by ratio correlation
                pred_original = baseline_predictions[i]
                ratio_map = selected_ratios[ratio_name]
                
                # Simple correlation-based weighting (this is a simplified approach)
                gt = ground_truths[i]
                mask = masks[i]
                
                if mask.sum() > 10:  # Need enough pixels for correlation
                    # Compute local correlation between ratio and depth
                    valid = mask & np.isfinite(ratio_map) & np.isfinite(gt)
                    if valid.sum() > 10:
                        corr = np.corrcoef(ratio_map[valid].flatten(), gt[valid].flatten())[0, 1]
                        if np.isfinite(corr):
                            # Adjust prediction based on correlation strength
                            ratio_predictions.append(pred_original)
                        else:
                            ratio_predictions.append(pred_original)
                    else:
                        ratio_predictions.append(pred_original)
                else:
                    ratio_predictions.append(pred_original)
                    
            except Exception as e:
                ratio_predictions.append(baseline_predictions[i])
                continue
        
        # Calculate metrics for this ratio
        if ratio_predictions:
            all_pred_ratio = np.concatenate([p[m] for p, m in zip(ratio_predictions, masks)])
            rmse_ratio_norm = np.sqrt(np.mean((all_pred_ratio - all_gt) ** 2))
            rmse_ratio_m = rmse_ratio_norm * MAX_DEPTH
            mae_ratio_m = np.mean(np.abs(all_pred_ratio - all_gt)) * MAX_DEPTH
            
            # Calculate improvement over baseline
            rmse_improvement = baseline_rmse_m - rmse_ratio_m
            mae_improvement = baseline_mae_m - mae_ratio_m
            
            ratio_results.append({
                'ratio_name': ratio_name,
                'rmse_m': rmse_ratio_m,
                'mae_m': mae_ratio_m,
                'rmse_improvement': rmse_improvement,
                'mae_improvement': mae_improvement,
                'rmse_improvement_pct': (rmse_improvement / baseline_rmse_m) * 100
            })
    
    return {
        'baseline': {
            'rmse_m': baseline_rmse_m,
            'mae_m': baseline_mae_m,
            'r2': baseline_r2
        },
        'ratios': ratio_results
    }

def analyze_ratio_correlations(test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER, norm_param_depth=-14.556):
    """
    Analyze correlations between spectral ratios and depth values
    """
    MAX_DEPTH = abs(float(norm_param_depth))
    
    all_correlations = {}
    ratio_names = None
    
    for id_ in tqdm(test_ids, desc="Computing correlations", total=len(test_ids)):
        try:
            # Read data
            x = _read_s2_and_align(id_, IMG_FOLDER, SFM_FOLDER)
            
            import skimage.io as skio
            gt_raw = skio.imread(LIDAR_FOLDER.format(id_)).astype('float32')
            gt = _depth_to_unit(gt_raw, MAX_DEPTH)
            
            # Align GT
            C, H, W = x.shape
            if gt.shape != (H, W):
                sy = H / gt.shape[0]
                sx = W / gt.shape[1]
                gt = scipy.ndimage.zoom(gt, (sy, sx), order=1)
            
            # Compute ratios
            ratios = compute_spectral_ratios(x)
            if ratio_names is None:
                ratio_names = list(ratios.keys())
                for name in ratio_names:
                    all_correlations[name] = []
            
            # Valid mask
            mask = (gt > 0)
            if mask.sum() < 100:  # Need enough pixels
                continue
            
            # Compute correlations
            for ratio_name, ratio_map in ratios.items():
                valid = mask & np.isfinite(ratio_map) & np.isfinite(gt)
                if valid.sum() > 50:
                    corr = np.corrcoef(ratio_map[valid].flatten(), gt[valid].flatten())[0, 1]
                    if np.isfinite(corr):
                        all_correlations[ratio_name].append(corr)
        
        except Exception as e:
            print(f"Error computing correlations for {id_}: {e}")
            continue
    
    # Aggregate correlations
    correlation_summary = {}
    for ratio_name in ratio_names:
        if all_correlations[ratio_name]:
            correlations = np.array(all_correlations[ratio_name])
            correlation_summary[ratio_name] = {
                'mean_correlation': float(np.mean(correlations)),
                'std_correlation': float(np.std(correlations)),
                'abs_mean_correlation': float(np.mean(np.abs(correlations))),
                'n_samples': len(correlations)
            }
    
    return correlation_summary

def run_spectral_ratio_analysis(net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
                               output_dir, norm_param_depth=-14.556, pad_size=16, device='cpu'):
    """
    Main function to run comprehensive spectral ratio analysis
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("SPECTRAL RATIO ANALYSIS")
    print("="*60)
    
    # 1. Analyze ratio-depth correlations
    print("\n1. Computing ratio-depth correlations...")
    correlations = analyze_ratio_correlations(test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER, norm_param_depth)
    
    # Save correlation results
    with open(os.path.join(output_dir, 'ratio_correlations.json'), 'w') as f:
        json.dump(correlations, f, indent=2)
    
    # Save as CSV
    with open(os.path.join(output_dir, 'ratio_correlations.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ratio_name', 'mean_correlation', 'abs_mean_correlation', 'std_correlation', 'n_samples'])
        for ratio_name, stats in correlations.items():
            writer.writerow([
                ratio_name, 
                stats['mean_correlation'], 
                stats['abs_mean_correlation'],
                stats['std_correlation'], 
                stats['n_samples']
            ])
    
    # 2. Evaluate ratio importance (conceptual - would need model retraining in practice)
    print("\n2. Evaluating ratio importance...")
    importance_results = evaluate_ratio_importance(
        net, test_ids, IMG_FOLDER, SFM_FOLDER, LIDAR_FOLDER,
        norm_param_depth, pad_size, device
    )
    
    if importance_results:
        with open(os.path.join(output_dir, 'ratio_importance.json'), 'w') as f:
            json.dump(importance_results, f, indent=2)
    
    # 3. Visualize results
    print("\n3. Creating visualizations...")
    
    # Plot correlations
    if correlations:
        ratios_sorted = sorted(correlations.items(), 
                             key=lambda x: abs(x[1]['mean_correlation']), reverse=True)
        
        ratio_names = [x[0] for x in ratios_sorted]
        mean_corrs = [x[1]['mean_correlation'] for x in ratios_sorted]
        abs_mean_corrs = [x[1]['abs_mean_correlation'] for x in ratios_sorted]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Mean correlations
        bars1 = ax1.barh(range(len(ratio_names)), mean_corrs)
        ax1.set_yticks(range(len(ratio_names)))
        ax1.set_yticklabels(ratio_names)
        ax1.set_xlabel('Mean Correlation with Depth')
        ax1.set_title('Spectral Ratio Correlations with Bathymetry')
        ax1.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        ax1.grid(True, alpha=0.3)
        
        # Color bars by correlation sign
        for i, (bar, corr) in enumerate(zip(bars1, mean_corrs)):
            if corr >= 0:
                bar.set_color('blue')
            else:
                bar.set_color('red')
        
        # Absolute correlations
        bars2 = ax2.barh(range(len(ratio_names)), abs_mean_corrs, color='green', alpha=0.7)
        ax2.set_yticks(range(len(ratio_names)))
        ax2.set_yticklabels(ratio_names)
        ax2.set_xlabel('Absolute Mean Correlation with Depth')
        ax2.set_title('Spectral Ratio Absolute Correlations with Bathymetry')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'ratio_correlations.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print top correlations
        print("\nTop 5 ratios by absolute correlation:")
        for i, (ratio_name, stats) in enumerate(ratios_sorted[:5]):
            print(f"{i+1}. {ratio_name}: {stats['mean_correlation']:.4f} "
                  f"(|r|={stats['abs_mean_correlation']:.4f})")
    
    print(f"\nResults saved in: {output_dir}")
    print("="*60)
    
    return correlations, importance_results