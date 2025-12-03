'''
Initial Pytorch Implementation: Panagiotis Agrafiotis (https://github.com/pagraf/Swin-BathyUNet)
Email: agrafiotis.panagiotis@gmail.com

Description:  Swin-BathyUNet, a deep learning model that combines U-Net with Swin Transformer self-attention 
layers and a cross-attention mechanism, tailored specifically for SDB. Swin-BathyUNet is designed to improve 
bathymetric accuracy by capturing long-range spatial relationships and can also function as a standalone solution 
for standard bathymetric mapping with various training depth data, independent of SfM-MVS output.
It outputs continuous values.

If you use this code please cite our paper: "Panagiotis Agrafiotis, Begüm Demir,
Deep learning-based bathymetry retrieval without in-situ depths using remote sensing imagery and SfM-MVS DSMs with data gaps,
ISPRS Journal of Photogrammetry and Remote Sensing,
Volume 225,
2025,
Pages 341-361,
ISSN 0924-2716,
https://doi.org/10.1016/j.isprsjprs.2025.04.020."

Modified to use DynamicTanh instead of LayerNorm.
'''

#parameters optimized for images of 720x720 pixels

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import LayerNorm2d

class WaterOpticsGuidance(nn.Module):
    """
    Builds a spatial guidance map M (B,1,H,W) from input multispectral/RGB using:
      - NDWI if NIR is available, else log(B/G).
    Also projects M into low-res token sets for cross-attn at multiple dims.
    """
    def __init__(self, in_channels, dim_list, patch_sizes, band_idx=None, eps=1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.dim_list = dim_list
        self.patch_sizes = patch_sizes
        self.eps = eps
        # band_idx lets you remap Sentinel-2 channel indices (0-based).
        # Default assumes [B, G, R, NIR] present; if not, falls back to B/G log-ratio.
        self.band_idx = band_idx or {"blue": 0, "green": 1, "nir": 3, "has_nir": (in_channels >= 4)}

        # One 1x1 projection per ViT branch to match its embed dim
        self.proj_tokens = nn.ModuleList([nn.Conv2d(1, d, kernel_size=1) for d in dim_list])

    def _guidance_map(self, x):
        # x: (B, C, H, W)
        # Try NDWI if NIR available: (G - NIR)/(G + NIR)
        if self.band_idx.get("has_nir", False) and self.band_idx.get("nir", None) is not None:
            g = x[:, self.band_idx["green"]:self.band_idx["green"]+1]
            n = x[:, self.band_idx["nir"]:self.band_idx["nir"]+1]
            ndwi = (g - n) / (g + n + self.eps)
            M = torch.sigmoid(ndwi)  # water→1, land→0 (loosely)
        else:
            # Fallback: log(B/G) (deeper water -> lower G relative to B)
            b = x[:, self.band_idx["blue"]:self.band_idx["blue"]+1] + self.eps
            g = x[:, self.band_idx["green"]:self.band_idx["green"]+1] + self.eps
            lg = torch.log(b) - torch.log(g)
            # Normalize to [0,1]
            M = torch.sigmoid((lg - lg.mean([2,3], keepdim=True)) / (lg.std([2,3], keepdim=True) + self.eps))
        return M.clamp(0, 1)

    def forward(self, x, out_sizes):
        """
        x: raw input (B,C,H,W)  (your original Sentinel image tensor)
        out_sizes: list of (H_i, W_i) spatial sizes that match ViT branches' token grids
                   (we will downsample M accordingly to make tokens)
        Returns:
            M (B,1,H,W), tokens_list: [ (B, N_i, dim_i), ... ]
        """
        B, C, H, W = x.shape
        M = self._guidance_map(x)  # (B,1,H,W)

        tokens_list = []
        for (d, ps, (Ho, Wo), proj) in zip(self.dim_list, self.patch_sizes, out_sizes, self.proj_tokens):
            # Project M to channel dim d, then average-pool to match token grid
            m_proj = proj(M)  # (B, d, H, W)
            # If your ViT uses patch_size=ps on a feature map of size (Hf, Wf),
            # its token grid is (Hf//ps, Wf//ps). We directly pool to (Ho, Wo).
            m_pooled = F.adaptive_avg_pool2d(m_proj, output_size=(Ho, Wo))  # (B, d, Ho, Wo)
            tokens = m_pooled.flatten(2).transpose(1, 2)  # (B, Ho*Wo, d)
            tokens_list.append(tokens)
        return M, tokens_list


class AttenuationGuidedSkip(nn.Module):
    """
    Gates skip features F using guidance map M:
      F' = F * (1 + sigmoid(Conv1x1(M)))    (per-pixel, per-channel)
    """
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Conv2d(1, channels, kernel_size=1, bias=True)

    def forward(self, F_in, M):
        # Resize M to match F_in
        M_r = F.interpolate(M, size=F_in.shape[2:], mode='bilinear', align_corners=False)
        w = torch.sigmoid(self.gamma(M_r))
        return F_in * (1.0 + w)


class DynamicTanh(nn.Module):
    def __init__(self, normalized_shape, channels_last, alpha_init_value=0.5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.alpha_init_value = alpha_init_value
        self.channels_last = channels_last
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
    
    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            x = x * self.weight + self.bias
        else:
            x = x * self.weight[:, None, None] + self.bias[:, None, None]
        return x
    
    def extra_repr(self):
        return f"normalized_shape={self.normalized_shape}, alpha_init_value={self.alpha_init_value}, channels_last={self.channels_last}"

def convert_ln_to_dyt(module):
    module_output = module
    if isinstance(module, nn.LayerNorm):
        module_output = DynamicTanh(module.normalized_shape, not isinstance(module, LayerNorm2d))
    for name, child in module.named_children():
        module_output.add_module(name, convert_ln_to_dyt(child))
    del module
    return module_output

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')  # Flatten spatial dimensions
        return x

class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(1) * (dim // num_heads) ** -0.5)

    def forward(self, query, key, value):
        B, N, C = query.shape
        qkv = self.qkv(query).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size, dropout=0.1):
        super(WindowAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(1) * (dim // num_heads) ** -0.5)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=32, shift_size=0, mlp_ratio=4., dropout=0.1):
        super(SwinTransformerBlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        # Replace LayerNorm with DynamicTanh
        self.norm1 = DynamicTanh(dim, channels_last=True)
        self.attn = WindowAttention(dim, num_heads, window_size, dropout=dropout)
        self.cross_attn = CrossAttention(dim, num_heads, dropout=dropout)  # Cross-attention layer
        self.norm2 = DynamicTanh(dim, channels_last=True)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            #nn.BatchNorm1d(mlp_hidden_dim),  # Add BatchNorm here
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden_dim, dim),
            #nn.BatchNorm1d(dim),  # Add BatchNorm here
            nn.Dropout(dropout)
        )

    def forward(self, x, H, W, cross_input=None):
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x  # Save the input for skip connection

        # Layer 1: Self-Attention
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + x  # Residual connection for attention layer

        # Cross-Attention (if cross_input is provided)
        if cross_input is not None:
            x = self.cross_attn(query=x, key=cross_input, value=cross_input)

        # Layer 2: MLP
        x = self.norm2(x)
        mlp_output = self.mlp(x)
        x = x + mlp_output  # Residual connection for MLP layer

        return x


# Helper Functions for Window Partition and Reverse

def window_partition(x, window_size):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    H_padded = H + pad_h
    W_padded = W + pad_w

    B = int(windows.shape[0] / (H_padded * W_padded / window_size / window_size))
    x = windows.view(B, H_padded // window_size, W_padded // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H_padded, W_padded, -1)
    return x[:, :H, :W, :].contiguous()

class VisionTransformer(nn.Module):
    def __init__(self, in_channels, embed_dim, depth, num_heads, window_size=32, mlp_ratio=4., dropout=0.1):
        super(VisionTransformer, self).__init__()
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size=32)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)
        self.transformer_blocks = nn.ModuleList([
            SwinTransformerBlock(embed_dim, num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, dropout=dropout)
            for i in range(depth)
        ])
        self.norm = DynamicTanh(embed_dim, channels_last=True)
        self.embed_dim = embed_dim  # <- keep for convenience

    def token_grid_size(self, H, W):
        ph = H // self.patch_embed.patch_size
        pw = W // self.patch_embed.patch_size
        return ph, pw

    def forward(self, x, cross_tokens=None):
        B, C, H, W = x.shape
        x = self.patch_embed(x)
        num_patches = (H // self.patch_embed.patch_size) * (W // self.patch_embed.patch_size)
        if self.pos_embed.shape[1] != num_patches:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, x.shape[-1]).to(x.device))

        x = x + self.pos_embed
        x = self.pos_drop(x)

        ph, pw = self.token_grid_size(H, W)
        for block in self.transformer_blocks:
            x = block(x, ph, pw, cross_input=cross_tokens)

        x = self.norm(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=ph, w=pw)
        return x

class UNetWithAttention(nn.Module):
    def __init__(self, in_channels, out_channels, depth=1, num_heads=8, dropout=0.1):
        super().__init__()
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)

        self.center = self.conv_block(512, 1024)

        self.vit1 = VisionTransformer(in_channels=512, embed_dim=512,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout)
        self.vit2 = VisionTransformer(in_channels=256, embed_dim=256,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout)
        self.vit3 = VisionTransformer(in_channels=128, embed_dim=128,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout)

        # NEW: guidance + gates
        self.guidance = WaterOpticsGuidance(
            in_channels=in_channels,
            dim_list=[self.vit1.embed_dim, self.vit2.embed_dim, self.vit3.embed_dim],
            patch_sizes=[self.vit1.patch_embed.patch_size,
                         self.vit2.patch_embed.patch_size,
                         self.vit3.patch_embed.patch_size],
            # For Sentinel-2, adjust if your channel order differs:
            band_idx={"blue": 0, "green": 1, "nir": 3, "has_nir": (in_channels >= 4)}
        )
        self.gate1 = AttenuationGuidedSkip(64)
        self.gate2 = AttenuationGuidedSkip(128)
        self.gate3 = AttenuationGuidedSkip(256)
        self.gate4 = AttenuationGuidedSkip(512)

        self.upconv4 = self.upconv(1024, 512)
        self.upconv3 = self.upconv(512, 256)
        self.upconv2 = self.upconv(256, 128)
        self.upconv1 = self.upconv(128, 64)

        self.decoder4 = self.conv_block(1024, 512)
        self.decoder3 = self.conv_block(512, 256)
        self.decoder2 = self.conv_block(256, 128)
        self.decoder1 = self.conv_block(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def upconv(self, in_channels, out_channels):
        return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):
        # --- Guidance from raw input ---
        B, C, H, W = x.shape

        # Sizes of token grids for each ViT branch
        e1_h, e1_w = H, W
        e2_h, e2_w = H // 2, W // 2
        e3_h, e3_w = H // 4, W // 4
        e4_h, e4_w = H // 8, W // 8

        # ViT token grids (after PatchEmbedding with ps=32)
        ph4, pw4 = self.vit1.token_grid_size(e4_h, e4_w)
        ph3, pw3 = self.vit2.token_grid_size(e3_h, e3_w)
        ph2, pw2 = self.vit3.token_grid_size(e2_h, e2_w)

        M, [tok4, tok3, tok2] = self.guidance(
            x, out_sizes=[(ph4, pw4), (ph3, pw3), (ph2, pw2)]
        )  # M:(B,1,H,W), tok*:(B, N, dim)

        # --- Encoder with guided skips ---
        e1 = self.encoder1(x)                    # (B,64,H,W)
        e1 = self.gate1(e1, M)

        e2 = self.encoder2(F.max_pool2d(e1, 2))  # (B,128,H/2,W/2)
        e2 = self.gate2(e2, M)

        e3 = self.encoder3(F.max_pool2d(e2, 2))  # (B,256,H/4,W/4)
        e3 = self.gate3(e3, M)

        e4 = self.encoder4(F.max_pool2d(e3, 2))  # (B,512,H/8,W/8)
        e4 = self.gate4(e4, M)

        center = self.center(F.max_pool2d(e4, 2))  # (B,1024,H/16,W/16)

        # --- Decoder with ViT+cross-attn guided by tokens ---
        d4 = self.upconv4(center)
        e4_vit = self.vit1(e4, cross_tokens=tok4)
        e4_vit = F.interpolate(e4_vit, size=d4.shape[2:], mode='bilinear', align_corners=False)
        d4 = self.decoder4(torch.cat([d4, e4_vit], dim=1))

        d3 = self.upconv3(d4)
        e3_vit = self.vit2(e3, cross_tokens=tok3)
        e3_vit = F.interpolate(e3_vit, size=d3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.decoder3(torch.cat([d3, e3_vit], dim=1))

        d2 = self.upconv2(d3)
        e2_vit = self.vit3(e2, cross_tokens=tok2)
        e2_vit = F.interpolate(e2_vit, size=d2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.decoder2(torch.cat([d2, e2_vit], dim=1))

        d1 = self.upconv1(d2)
        d1 = self.decoder1(torch.cat([d1, e1], dim=1))

        return self.final_conv(d1)

