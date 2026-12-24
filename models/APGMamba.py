import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from functools import partial
import math
import numpy as np
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from torch.nn import TransformerEncoderLayer, TransformerEncoder


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channel // reduction, channel, bias=False)
        )

    def forward(self, x):
        # x shape: [B, H, W, C]
        B, H, W, C = x.shape
        x_flat = x.reshape(B, H * W, C)

        avg_out = self.avg_pool(x_flat.transpose(1, 2)).reshape(B, C)
        max_out = self.max_pool(x_flat.transpose(1, 2)).reshape(B, C)

        out = torch.sigmoid(self.mlp(avg_out) + self.mlp(max_out)).reshape(B, 1, 1, C)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, H, W, C]
        B, H, W, C = x.shape
        x_perm = x.permute(0, 3, 1, 2)  # [B, C, H, W]

        avg_out = torch.mean(x_perm, dim=1, keepdim=True)
        max_out, _ = torch.max(x_perm, dim=1, keepdim=True)

        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)

        out = out.permute(0, 2, 3, 1)  # [B, H, W, 1]
        return x * out


class CBAMModule(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_att = ChannelAttention(channel, reduction)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class BiAttn(nn.Module):
    def __init__(self, in_channels, act_ratio=0.125, act_fn=nn.GELU, gate_fn=nn.Sigmoid):
        super().__init__()
        reduce_channels = int(in_channels * act_ratio)
        self.norm = nn.LayerNorm(in_channels)
        self.global_reduce = nn.Linear(in_channels, reduce_channels)
        self.local_reduce = nn.Linear(in_channels, reduce_channels)
        self.act_fn = act_fn()
        self.channel_select = nn.Linear(reduce_channels, in_channels)
        self.spatial_select = nn.Linear(reduce_channels * 2, 1)
        self.gate_fn = gate_fn()

    def forward(self, input):
        ori_x = input
        x = self.norm(input)
        x_global = x.mean(1, keepdim=True)
        x_global = self.act_fn(self.global_reduce(x_global))
        x_local = self.act_fn(self.local_reduce(x))

        c_attn = self.channel_select(x_global)
        c_attn = self.gate_fn(c_attn)  # [B, 1, C]
        s_attn = self.spatial_select(torch.cat([x_local, x_global.expand(-1, x.shape[1], -1)], dim=-1))
        s_attn = self.gate_fn(s_attn)  # [B, N, 1]

        attn = c_attn * s_attn  # [B, N, C]
        return ori_x * attn


# Patch Embedding
class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


# Patch Merging (Downsample)
class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


# Patch Expand (Upsample)
class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm, out_dim=None):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        x = self.expand(x)
        B, H, W, C = x.shape
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C // 4)
        x = self.norm(x)
        return x


class FinalPatchExpand_X4(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, (dim_scale ** 2) * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        x = self.expand(x)
        B, H, W, C = x.shape
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale,
                      c=C // (self.dim_scale ** 2))
        x = self.norm(x)
        return x


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        if self.expand is None:
            self.expand = 2
        if 'constrain_ss2d_expand' in kwargs and kwargs['constrain_ss2d_expand']:
            if d_model >= 384:
                self.expand = 1
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.no_act_branch = kwargs['no_act_branch'] if 'no_act_branch' in kwargs and kwargs['no_act_branch'] else False
        if self.no_act_branch:
            self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        else:
            self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()
        self.bi_scan = kwargs['bi_scan'] if 'bi_scan' in kwargs else None
        self.merge_attn = kwargs['merge_attn'] if 'merge_attn' in kwargs else None
        if self.merge_attn:
            self.attn = BiAttn(self.d_inner, act_ratio=.2)
        if not self.bi_scan:
            self.x_proj = (
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            )
            self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
            del self.x_proj
            self.dt_projs = (
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
            )
            self.dt_projs_weight = nn.Parameter(
                torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
            self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
            del self.dt_projs
            self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
            self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        else:
            self.x_proj = (
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
                nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            )
            self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=2, N, inner)
            del self.x_proj
            self.dt_projs = (
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
                self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                             **factory_kwargs),
            )
            self.dt_projs_weight = nn.Parameter(
                torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=2, inner, rank)
            self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=2, inner)
            del self.dt_projs
            self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=2, merge=True)  # (K=2, D, N)
            self.Ds = self.D_init(self.d_inner, copies=2, merge=True)  # (K=2, D, N)
        self.forward_core = self.forward_corev2
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_corev2(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn
        B, C, H, W = x.shape
        L = H * W
        if self.bi_scan:
            K = 2
        else:
            K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        if self.bi_scan:
            if self.bi_scan == 'xs':
                xs = torch.stack([x.view(B, -1, L), torch.flip(x.view(B, -1, L), dims=[-1])], dim=1)
            else:
                xs = x_hwwh
        else:
            xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        D, N = self.A_logs.shape
        out_y = []
        for i in range(K):
            yi = self.selective_scan(
                xs.view(B, K, -1, L)[:, i], dts.view(B, K, -1, L)[:, i],
                As.view(K, -1, N)[i], Bs[:, i].unsqueeze(1), Cs[:, i].unsqueeze(1), Ds.view(K, -1)[i],
                delta_bias=dt_projs_bias.view(K, -1)[i],
                delta_softplus=True,
            ).view(B, -1, L)
            out_y.append(yi)
        if self.merge_attn:
            out_y = [rearrange(self.attn(rearrange(out, 'b d l -> b l d')), 'b l d -> b d l') for out in out_y]
        out_y = torch.stack(out_y, dim=1)
        assert out_y.dtype == torch.float
        if self.bi_scan:
            if self.bi_scan == 'xs':
                inv_y = torch.flip(out_y[:, 1], dims=[-1]).view(B, -1, L)
                y = out_y[:, 0] + inv_y
            else:
                wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
                y = out_y[:, 0] + wh_y
            y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        else:
            inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
            wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
            invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
            y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
            y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y).to(x.dtype)
        return y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        if self.no_act_branch:
            x = self.in_proj(x)
        else:
            xz = self.in_proj(x)
            x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y = self.forward_core(x)
        if not self.no_act_branch:
            y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


# SS2D Block
class SS2DBlock(nn.Module):
    def __init__(self, d_model, dropout=0., d_state=16, **kwargs):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.act = nn.SiLU()
        self.ss2d = SS2D(d_model=d_model, dropout=dropout, d_state=d_state, **kwargs)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    def forward(self, x):
        B, H, W, C = x.shape

        x = self.in_proj(x)

        x_conv = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        x_conv = self.dw_conv(x_conv)
        x_conv = x_conv.permute(0, 2, 3, 1)  # [B, H, W, C]

        x = self.act(x_conv)

        x = self.ss2d(x)

        x = self.norm(x)

        x = self.out_proj(x)

        if self.dropout is not None:
            x = self.dropout(x)

        return x


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0., norm_layer=partial(nn.LayerNorm, eps=1e-6), attn_drop_rate=0.0,
                 d_state=16, **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2DBlock(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = nn.Identity()

    def forward(self, input):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x


class MultiScaleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv3 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv5 = nn.Conv2d(in_ch, out_ch, 5, padding=2)
        self.conv7 = nn.Conv2d(in_ch, out_ch, 7, padding=3)
        self.norm = nn.LayerNorm(out_ch)
    def forward(self, x):
        # x: [B, H, W, C]
        x_perm = x.permute(0, 3, 1, 2)  # [B, C, H, W]
        out = self.conv3(x_perm) + self.conv5(x_perm) + self.conv7(x_perm)
        out = out.permute(0, 2, 3, 1)   # [B, H, W, C]
        return self.norm(out)

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        # x: [B, H, W, C]
        b, h, w, c = x.shape
        y = self.avg_pool(x.permute(0, 3, 1, 2)).view(b, c)
        y = self.fc(y).view(b, 1, 1, c)
        return x * y

# MHALF (Multi-level Hierarchical Adaptive Layer with Local-Global Feature Fusion)
class MHALF(nn.Module):
    def __init__(self, dim, depth, attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm, d_state=32, level=0,
                 **kwargs):
        super().__init__()
        self.depth = depth
        self.level = level

        # 1. VSS blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            adaptive_d_state = d_state * (1 + level * 0.25)
            block = VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=int(adaptive_d_state),
                **kwargs
            )
            self.blocks.append(block)

        # 2. Level-specific enhancement
        if level == 0:
            self.multi_scale_conv = MultiScaleConv(dim, dim)
            self.g_detail = nn.Parameter(torch.tensor(-2.0))
        if level == 1:
            self.se_block = SEBlock(dim)
            self.g_se = nn.Parameter(torch.tensor(-2.0))
        if level == 2:
            # Level 2: Transformer encoder over three sampled VSS blocks
            self.transformer_layer = TransformerEncoderLayer(
                d_model=dim, nhead=8, dim_feedforward=dim*4, activation='gelu', batch_first=True
            )
            self.transformer_encoder = TransformerEncoder(self.transformer_layer, num_layers=1)
            self.g_ms = nn.Parameter(torch.tensor(-2.0))
        if level == 3:
            self.global_context = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            self.g_gc = nn.Parameter(torch.tensor(-2.0))

        # 3. Shared cross-level projection
        self.shared_projection = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim)
        )
        self.shared_gate = nn.Parameter(torch.tensor(-2.0))

        # 4. Output residual gate
        self.output_gate = nn.Parameter(torch.ones(1) * 0.5)
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, H, W, C = x.shape
        identity = x
        layer_outputs = []

        # VSS blocks
        for i, block in enumerate(self.blocks):
            x = block(x)
            layer_outputs.append(x)

        # Level-specific enhancement
        if self.level == 0:
            detail = self.multi_scale_conv(x)
            x = x + torch.sigmoid(self.g_detail) * torch.tanh(detail - x)
        elif self.level == 1:
            se_out = self.se_block(x)
            x = x + torch.sigmoid(self.g_se) * torch.tanh(se_out - x)
        elif self.level == 2 and len(layer_outputs) >= 3:
            features = []
            sample_indices = np.linspace(0, len(layer_outputs) - 1, 3).astype(int)
            for i, idx in enumerate(sample_indices):
                feat = layer_outputs[idx]  # [B, H, W, C]
                features.append(feat)
            # Concatenate along the height dimension: [B, 3*H, W, C]
            features_cat = torch.cat(features, dim=1)  # [B, 3*H, W, C]
            B, H3, W, C = features_cat.shape
            features_seq = features_cat.reshape(B, H3*W, C)
            # Transformer encoder
            ms_output = self.transformer_encoder(features_seq)  # [B, H3*W, C]
            ms_output = ms_output.reshape(B, H3, W, C)[:, :H, :, :]  # Keep the first H rows
            x = x + torch.sigmoid(self.g_ms) * torch.tanh(ms_output)
        elif self.level == 3:
            global_feat = self.global_context(x)
            x = x + torch.sigmoid(self.g_gc) * torch.tanh(global_feat)

        # Shared cross-level projection
        x = x + torch.sigmoid(self.shared_gate) * self.shared_projection(x)

        # Output residual gate
        output_weight = torch.sigmoid(self.output_gate)
        x = x + output_weight * identity

        x = self.layer_norm(x)
        return x


# PCGMB: Physics-guided Channel-Gated Modulation Branch
class PCGMB(nn.Module):
    def __init__(self, in_chans=3, dim=32, no_ordering=False):
        super().__init__()
        self.no_ordering = no_ordering
        # Color feature extraction
        self.color_extract = nn.Sequential(
            nn.Conv2d(in_chans, dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(dim),
            nn.GELU()
        )

        # Per-channel enhancement (one branch per RGB channel)
        self.channel_enhance = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim // 2, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(dim // 2, 1, kernel_size=1),
                nn.Sigmoid()
            ) for _ in range(3)  # R, G, B
        ])

        # Global color balance
        self.color_balance = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * 2, 3, kernel_size=1),
            nn.Sigmoid()
        )

        # Transmission estimation: predicts a three-channel transmission map
        # instead of a single-channel depth map
        self.transmission_estimate = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim * 2, 3, kernel_size=1),  # 3-channel transmission map
            nn.Sigmoid()
        )

        # Final color mapping
        self.color_map = nn.Sequential(
            nn.Conv2d(dim + 3, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, 3, kernel_size=1)
        )

        # Learnable channel coefficients
        # Initialized following the attenuation order: R > G > B
        if no_ordering:
            # no_ordering control: one shared scalar instead of channel-specific coefficients
            self.channel_weights = nn.Parameter(torch.tensor(0.8))
        else:
            self.channel_weights = nn.Parameter(torch.tensor([1.2, 0.8, 0.4]))

    def forward(self, x):
        # Color features
        feat = self.color_extract(x)

        # Three-channel transmission map
        transmission_maps = self.transmission_estimate(feat)  # [B,3,H,W]

        # Per-channel enhancement maps
        channel_weights = [enhance(feat) for enhance in self.channel_enhance]

        # Global color balance factor
        color_weight = self.color_balance(feat)
        b, c, _, _ = x.shape
        h, w = x.shape[2], x.shape[3]
        expanded_color_weight = color_weight.expand(b, c, h, w)

        # Refined color image
        feat_color = torch.cat([feat, x], dim=1)
        color_refined = self.color_map(feat_color)

        # Split RGB channels
        channels_orig = torch.split(x, 1, dim=1)  # input channels
        channels_refined = torch.split(color_refined, 1, dim=1)  # refined channels

        # Adaptive blending
        results = []
        for i, (orig, refined, weight) in enumerate(zip(channels_orig, channels_refined, channel_weights)):
            # Channel-dependent restoration strength
            if self.no_ordering:
                channel_factor = torch.sigmoid(self.channel_weights + 0.5)
            else:
                channel_factor = torch.sigmoid(self.channel_weights[i] + 0.5)

            # Transmission complement: 1 - T_c
            transmission_factor = 1.0 - transmission_maps[:, i:i + 1, :, :]

            # Local content weight and global color balance
            if self.no_ordering:
                local_factor = weight
                balance_factor = expanded_color_weight[:, i:i + 1, :, :]
            else:
                local_factor = weight * (1.0 + (2 - i) * 0.25)
                balance_factor = expanded_color_weight[:, i:i + 1, :, :] * (1.0 + (2 - i) * 0.15)

            # Combine all factors
            combined_factor = channel_factor * transmission_factor * local_factor * balance_factor
            combined_factor = torch.clamp(combined_factor, 0.2, 1.5)

            # Blend the original and refined channels
            result = orig + (refined - orig) * combined_factor
            results.append(result)

        # Concatenate RGB channels
        result = torch.cat(results, dim=1)
        return result

class APGMamba(nn.Module):
    """Adaptive Physics-guided Mamba Network for underwater image enhancement."""
    def __init__(self, in_chans=3, out_chans=3, norm_layer=nn.LayerNorm, no_ordering=False):
        super().__init__()
        dims = [96, 192, 384, 768]
        depths = [3, 3, 9, 3]
        # Patch embedding
        self.patch_embed = PatchEmbed2D(patch_size=4, in_chans=in_chans, embed_dim=dims[0], norm_layer=norm_layer)
        # Encoder
        self.encoder1 = MHALF(dim=dims[0], depth=depths[0], level=0, norm_layer=norm_layer)
        self.encoder1_attn = CBAMModule(channel=dims[0])
        self.down1 = PatchMerging2D(dim=dims[0], norm_layer=norm_layer)

        self.encoder2 = MHALF(dim=dims[1], depth=depths[1], level=1, norm_layer=norm_layer)
        self.encoder2_attn = CBAMModule(channel=dims[1])
        self.down2 = PatchMerging2D(dim=dims[1], norm_layer=norm_layer)

        self.encoder3 = MHALF(dim=dims[2], depth=depths[2], level=2, norm_layer=norm_layer)
        self.encoder3_attn = CBAMModule(channel=dims[2])
        self.down3 = PatchMerging2D(dim=dims[2], norm_layer=norm_layer)

        # Bottleneck
        self.bottleneck = MHALF(dim=dims[3], depth=depths[3], level=3, norm_layer=norm_layer)
        self.bottleneck_attn = CBAMModule(channel=dims[3])

        # Decoder
        self.up3 = PatchExpand(dim=dims[3], dim_scale=2, norm_layer=norm_layer)
        self.decoder3 = MHALF(dim=dims[2], depth=depths[2], level=2, norm_layer=norm_layer)
        self.decoder3_attn = CBAMModule(channel=dims[2])

        self.up2 = PatchExpand(dim=dims[2], dim_scale=2, norm_layer=norm_layer)
        self.decoder2 = MHALF(dim=dims[1], depth=depths[1], level=1, norm_layer=norm_layer)
        self.decoder2_attn = CBAMModule(channel=dims[1])

        self.up1 = PatchExpand(dim=dims[1], dim_scale=2, norm_layer=norm_layer)
        self.decoder1 = MHALF(dim=dims[0], depth=depths[0], level=0, norm_layer=norm_layer)
        self.decoder1_attn = CBAMModule(channel=dims[0])

        # Output head
        self.final_expand = FinalPatchExpand_X4(dim=dims[0], dim_scale=4, norm_layer=norm_layer)
        self.head = nn.Conv2d(dims[0], out_chans, kernel_size=1)

        # PCGMB branch
        self.color_branch = PCGMB(in_chans=in_chans, dim=32, no_ordering=no_ordering)

        # Spatially adaptive fusion gate
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # PCGMB branch
        x_color = self.color_branch(x)

        # Encoder
        x1 = self.patch_embed(x)  # [B, H/4, W/4, 96]
        x2 = self.encoder1(x1)
        x2 = self.encoder1_attn(x2)
        x2_down = self.down1(x2)  # [B, H/8, W/8, 192]
        x3 = self.encoder2(x2_down)
        x3 = self.encoder2_attn(x3)
        x3_down = self.down2(x3)  # [B, H/16, W/16, 384]
        x4 = self.encoder3(x3_down)
        x4 = self.encoder3_attn(x4)
        x4_down = self.down3(x4)  # [B, H/32, W/32, 768]

        # Bottleneck
        x5 = self.bottleneck(x4_down)  # [B, H/32, W/32, 768]
        x5 = self.bottleneck_attn(x5)

        # Decoder
        x6 = self.up3(x5)  # [B, H/16, W/16, 384]
        x6 = x6 + x4
        x6 = self.decoder3(x6)
        x6 = self.decoder3_attn(x6)

        x7 = self.up2(x6)  # [B, H/8, W/8, 192]
        x7 = x7 + x3
        x7 = self.decoder2(x7)
        x7 = self.decoder2_attn(x7)

        x8 = self.up1(x7)  # [B, H/4, W/4, 96]
        x8 = x8 + x2
        x8 = self.decoder1(x8)
        x8 = self.decoder1_attn(x8)

        x9 = self.final_expand(x8)  # [B, H, W, 96]
        out = self.head(x9.permute(0, 3, 1, 2))  # [B, 3, H, W]

        # Fuse backbone output and PCGMB output with the spatial gate
        fusion_input = torch.cat([out, x_color], dim=1)  # [B, 6, H, W]
        weight = self.fusion_gate(fusion_input)          # [B, 1, H, W]
        out = (1 - weight) * out + weight * x_color

        return out

if __name__ == '__main__':
    from thop import profile
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = torch.randn(1, 3, 256, 256).to(device)
    model = APGMamba(in_chans=3).to(device)
    out = model(data)
    print(out.shape)
    flops, params = profile(model, (data,))
    print(f'FLOPs: {flops / 1e9:.2f}G, Params: {params / 1e6:.2f}M')
