# parameters optimized for images of 720x720 pixels

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ----------------------------
# Patch Embedding
# ----------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')  # Flatten spatial dimensions
        return x

# ----------------------------
# Fixed Cross-Attention (true Q/K/V from query & context)
# ----------------------------
class CrossAttention(nn.Module):
    def __init__(self, dim_q, dim_kv, num_heads, dropout=0.1):
        super().__init__()
        assert dim_q % num_heads == 0, "dim_q must be divisible by num_heads"
        self.num_heads = num_heads
        self.dim_q = dim_q

        self.q_proj = nn.Linear(dim_q, dim_q, bias=False)
        self.k_proj = nn.Linear(dim_kv, dim_q, bias=False)
        self.v_proj = nn.Linear(dim_kv, dim_q, bias=False)

        self.proj = nn.Linear(dim_q, dim_q)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        head_dim = dim_q // num_heads
        self.scale = nn.Parameter(torch.tensor(head_dim ** -0.5, dtype=torch.float32))

    def forward(self, query, key, value):
        # query: (B, Nq, Cq) ; key/value: (B, Nk, Ckv)
        B, Nq, Cq = query.shape
        Nk = key.shape[1]

        q = self.q_proj(query).reshape(B, Nq, self.num_heads, Cq // self.num_heads).transpose(1, 2)  # (B,h,Nq,d)
        k = self.k_proj(key)  .reshape(B, Nk, self.num_heads, Cq // self.num_heads).transpose(1, 2)  # (B,h,Nk,d)
        v = self.v_proj(value).reshape(B, Nk, self.num_heads, Cq // self.num_heads).transpose(1, 2)  # (B,h,Nk,d)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, Nq, Cq)
        x = self.proj_drop(self.proj(x))
        return x

# ----------------------------
# Windowed Self-Attention
# ----------------------------
class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        head_dim = dim // num_heads
        self.scale = nn.Parameter(torch.tensor(head_dim ** -0.5, dtype=torch.float32))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B,h,N,d)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x

# ----------------------------
# Swin-style Transformer Block with Self + Cross Attention
# ----------------------------
class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=32, shift_size=0, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        # Pre-norms
        self.norm1 = nn.LayerNorm(dim)            # for self-attn
        self.norm_cross = nn.LayerNorm(dim)       # for cross-attn
        self.norm2 = nn.LayerNorm(dim)            # for MLP

        # Attentions
        self.attn = WindowAttention(dim, num_heads, window_size, dropout=dropout)
        self.cross_attn = CrossAttention(dim_q=dim, dim_kv=dim, num_heads=num_heads, dropout=dropout)

        # MLP
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, H, W, cross_input=None):
        """
        x: (B, L, C) tokens; L = H*W
        cross_input: (B, L_ctx, C) tokens (optional)
        """
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        # ----- Self-Attention on windows -----
        shortcut = x
        x_sa = self.norm1(x)
        x_sa_img = x_sa.view(B, H, W, C)

        if self.shift_size > 0:
            x_shifted = torch.roll(x_sa_img, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            x_shifted = x_sa_img

        x_windows = window_partition(x_shifted, self.window_size)              # (B*nW, Ws, Ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C) # (B*nW, Ws^2, C)

        attn_windows = self.attn(x_windows)                                    # (B*nW, Ws^2, C)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        x_shifted = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            x_sa_out = torch.roll(x_shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x_sa_out = x_shifted

        x_sa_out = x_sa_out.view(B, H * W, C)
        x = shortcut + x_sa_out  # residual after self-attn

        # ----- Optional Cross-Attention -----
        if cross_input is not None:
            x = x + self.cross_attn(self.norm_cross(x), cross_input, cross_input)

        # ----- MLP -----
        x = x + self.mlp(self.norm2(x))
        return x

# ----------------------------
# Helper functions for windows
# ----------------------------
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

# ----------------------------
# ViT wrapper with optional context (for cross-attention)
# ----------------------------
class VisionTransformer(nn.Module):
    def __init__(self, in_channels, embed_dim, depth, num_heads, window_size=32, mlp_ratio=4., dropout=0.1, context_channels=None, patch_size=32):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size=patch_size)
        self.context_embed = PatchEmbedding(context_channels, embed_dim, patch_size=patch_size) if context_channels is not None else None

        # Positional embedding for the main stream (will adapt to token count at runtime)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, embed_dim))  # placeholder, resized on first forward
        self.pos_drop = nn.Dropout(p=dropout)

        self.transformer_blocks = nn.ModuleList([
            SwinTransformerBlock(embed_dim, num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, dropout=dropout)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, context=None):
        B, C, H, W = x.shape

        # Main tokens
        x = self.patch_embed(x)  # (B, N, C)
        Ht = H // self.patch_size
        Wt = W // self.patch_size
        num_patches = Ht * Wt

        # Ensure positional embedding size matches main token count
        if self.pos_embed.shape[1] != num_patches:
            # Reinitialize to the correct length (keeps behavior consistent with your original code)
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, x.shape[-1], device=x.device))

        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Context tokens for cross-attention (optional)
        ctx_tokens = None
        if context is not None and self.context_embed is not None:
            ctx_tokens = self.context_embed(context)  # (B, N_ctx, C)

        # Transformer blocks (self + optional cross)
        for block in self.transformer_blocks:
            x = block(x, Ht, Wt, cross_input=ctx_tokens)

        x = self.norm(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=Ht, w=Wt)  # back to feature map
        return x

# ----------------------------
# U-Net with ViT (self + cross-attention at skip levels)
# ----------------------------
class UNetWithAttention(nn.Module):
    def __init__(self, in_channels, out_channels, depth=1, num_heads=8, dropout=0.1):
        super().__init__()
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)

        self.center = self.conv_block(512, 1024)

        # ViT blocks at three skip levels; each can cross-attend to the decoder feature from above
        self.vit1 = VisionTransformer(in_channels=512, embed_dim=512,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout,
                                      context_channels=512, patch_size=32)
        self.vit2 = VisionTransformer(in_channels=256, embed_dim=256,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout,
                                      context_channels=256, patch_size=32)
        self.vit3 = VisionTransformer(in_channels=128, embed_dim=128,
                                      depth=depth, num_heads=num_heads,
                                      window_size=64, dropout=dropout,
                                      context_channels=128, patch_size=32)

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
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def upconv(self, in_channels, out_channels):
        return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):
        # ----- Encoder -----
        e1 = self.encoder1(x)                     # C=64,  H/1
        e2 = self.encoder2(F.max_pool2d(e1, 2))   # C=128, H/2
        e3 = self.encoder3(F.max_pool2d(e2, 2))   # C=256, H/4
        e4 = self.encoder4(F.max_pool2d(e3, 2))   # C=512, H/8

        center = self.center(F.max_pool2d(e4, 2)) # C=1024, H/16

        # ----- Decoder + (Self + Cross) Attention at each skip -----
        # Level 4 (attend e4 with context from upsampled center)
        d4 = self.upconv4(center)                 # C=512, H/8
        e4_vit = self.vit1(e4, context=d4)        # self + cross(d4)
        e4_vit = F.interpolate(e4_vit, size=d4.shape[2:], mode='bilinear', align_corners=False)
        d4_out = self.decoder4(torch.cat([d4, e4_vit], dim=1))  # -> C=512

        # Level 3 (attend e3 with context from upsampled d4_out)
        d3 = self.upconv3(d4_out)                 # C=256, H/4
        e3_vit = self.vit2(e3, context=d3)
        e3_vit = F.interpolate(e3_vit, size=d3.shape[2:], mode='bilinear', align_corners=False)
        d3_out = self.decoder3(torch.cat([d3, e3_vit], dim=1))  # -> C=256

        # Level 2 (attend e2 with context from upsampled d3_out)
        d2 = self.upconv2(d3_out)                 # C=128, H/2
        e2_vit = self.vit3(e2, context=d2)
        e2_vit = F.interpolate(e2_vit, size=d2.shape[2:], mode='bilinear', align_corners=False)
        d2_out = self.decoder2(torch.cat([d2, e2_vit], dim=1))  # -> C=128

        # Level 1 (plain U-Net fuse with e1)
        d1 = self.upconv1(d2_out)                 # C=64,  H/1
        d1 = self.decoder1(torch.cat([d1, e1], dim=1))          # -> C=64

        return self.final_conv(d1)
