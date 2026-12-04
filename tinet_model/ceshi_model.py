from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import repeat
from center_position_texture import Estimate_ResBlock1
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Estimate_ResnetBlock(nn.Module):
    def __init__(self, dim, dilation, use_spectral_norm=False, use_dropout=False):
        super(Estimate_ResnetBlock, self).__init__()
        conv_block = [
            nn.ReflectionPad2d(dilation),
            nn.Conv2d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=3,
                padding=0,
                dilation=dilation,
                bias=not use_spectral_norm
            ),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=False),

            nn.ReflectionPad2d(1),
            nn.Conv2d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=3,
                padding=0,
                dilation=1,
                bias=not use_spectral_norm
            ),
            nn.BatchNorm2d(dim),
        ]

        if use_dropout:
            conv_block = conv_block + [nn.Dropout(0.5)]

        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class GSSM(nn.Module):
    def __init__(self, dim, d_state=8, mlp_ratio=2.):
        super().__init__()

        self.dim = dim

        hidden = int(dim * mlp_ratio)

        self.in_proj = nn.Conv2d(
            dim,
            hidden,
            kernel_size=1
        )

        self.cpe = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden
        )

        self.mamba = Selective_Scan(
            d_model=hidden,
            d_state=d_state,
            expand=1
        )

        self.norm = nn.LayerNorm(hidden)

        self.out_proj = nn.Linear(
            hidden,
            dim
        )

    def forward(self, x, global_weight):


        B, C, H, W = x.shape

        x = self.in_proj(x)

        x = x + self.cpe(x)

        hidden = x.shape[1]

        x = x.flatten(2).transpose(1, 2).contiguous()

        x = self.mamba(
            x,
            global_weight
        )

        x = self.norm(x)

        x = self.out_proj(x)

        x = x.transpose(1, 2).reshape(
            B, C, H, W
        ).contiguous()

        return x


class Selective_Scan(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )

        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=True)

        self.Ds = self.D_init(self.d_inner, copies=1, merge=True)

        self.selective_scan = selective_scan_fn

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

    def forward_core(self, x: torch.Tensor, global_weight):

        B, L, C = x.shape

        K = 1

        xs = x.permute(0, 2, 1).view(B, 1, C, L).contiguous()

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)

        Cs = Cs.float().view(B, K, -1, L) + global_weight

        Ds = self.Ds.float().view(-1)

        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        return out_y[:, 0]

    def forward(self, x: torch.Tensor, global_weight,  **kwargs):
        y = self.forward_core(x, global_weight)
        y = y.permute(0, 2, 1).contiguous()
        return y


class AdaptiveFFTBranch(nn.Module):


    def __init__(
        self,
        dim,
        num_radial_bins=16,
        reduction=4,
        temperature=0.05
    ):
        super().__init__()

        self.dim = dim
        self.num_radial_bins = num_radial_bins
        self.temperature = temperature

        hidden = max(dim // reduction, 4)

        radial_hidden = max(num_radial_bins // 2, 4)

        self.boundary_predictor = nn.Sequential(
            nn.Linear(num_radial_bins, radial_hidden),
            nn.GELU(),
            nn.Linear(radial_hidden, 2)
        )

        self.low_channel_att = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1),
            nn.Sigmoid()
        )

        self.mid_dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
            groups=dim
        )

        self.high_spectral_att = nn.Sequential(
            nn.Conv2d(
                2,
                1,
                kernel_size=3,
                padding=1
            ),
            nn.Sigmoid()
        )

        self.out_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1
        )

    def build_radius_map(self, H, W, device, dtype):


        y = torch.arange(
            H,
            device=device,
            dtype=dtype
        )

        x = torch.arange(
            W,
            device=device,
            dtype=dtype
        )

        yy, xx = torch.meshgrid(
            y,
            x,
            indexing='ij'
        )

        cy = H // 2
        cx = W // 2

        R = torch.sqrt(
            (yy - cy) ** 2 +
            (xx - cx) ** 2
        )

        R = R / (R.max() + 1e-6)

        return R.unsqueeze(0).unsqueeze(0)

    def radial_spectrum_encoding(self, amplitude, R):


        B, C, H, W = amplitude.shape

        amp = torch.log1p(amplitude)

        amp = amp.mean(
            dim=1,
            keepdim=True
        )

        radial_features = []

        K = self.num_radial_bins


        for k in range(K):

            r_min = k / K
            r_max = (k + 1) / K

            ring_mask = (
                (R >= r_min) &
                (R < r_max)
            ).to(amp.dtype)

            denom = ring_mask.sum(
                dim=(-2, -1),
                keepdim=True
            ).clamp_min(1.0)

            energy = (
                amp * ring_mask
            ).sum(
                dim=(-2, -1),
                keepdim=True
            ) / denom

            radial_features.append(
                energy[:, 0, 0, 0]
            )

        E = torch.stack(
            radial_features,
            dim=-1
        )

        return E

    def predict_boundaries(self, E):


        raw = self.boundary_predictor(E)

        a = raw[:, 0:1]
        b = raw[:, 1:2]

        tau1 = torch.sigmoid(a)

        tau2 = (
            tau1 +
            (1.0 - tau1) *
            torch.sigmoid(b)
        )

        tau1 = tau1[:, :, None, None]
        tau2 = tau2[:, :, None, None]

        return tau1, tau2

    def build_soft_masks(
        self,
        R,
        tau1,
        tau2
    ):


        T = self.temperature

        ML = torch.sigmoid(
            (tau1 - R) / T
        )

        MH = torch.sigmoid(
            (R - tau2) / T
        )

        MM = (
            torch.sigmoid(
                (R - tau1) / T
            )
            *
            torch.sigmoid(
                (tau2 - R) / T
            )
        )

        total = ML + MM + MH + 1e-6

        ML = ML / total
        MM = MM / total
        MH = MH / total

        return ML, MM, MH

    def forward(self, x):

        B, C, H, W = x.shape

        F_complex = torch.fft.fft2(
            x,
            dim=(-2, -1)
        )

        F_shift = torch.fft.fftshift(
            F_complex,
            dim=(-2, -1)
        )

        amplitude = torch.abs(F_shift)
        phase = torch.angle(F_shift)


        R = self.build_radius_map(
            H,
            W,
            device=x.device,
            dtype=x.dtype
        )


        E = self.radial_spectrum_encoding(
            amplitude,
            R
        )


        tau1, tau2 = self.predict_boundaries(E)


        ML, MM, MH = self.build_soft_masks(
            R,
            tau1,
            tau2
        )


        A_L = amplitude * ML
        A_M = amplitude * MM
        A_H = amplitude * MH


        low_descriptor = F.adaptive_avg_pool2d(
            A_L,
            output_size=1
        )

        low_weight = self.low_channel_att(
            low_descriptor
        )

        A_L = A_L * (1.0 + low_weight)

        mid_weight = torch.sigmoid(
            self.mid_dwconv(A_M)
        )

        A_M = A_M * (1.0 + mid_weight)

        high_avg = A_H.mean(
            dim=1,
            keepdim=True
        )

        high_max = A_H.max(
            dim=1,
            keepdim=True
        )[0]

        high_descriptor = torch.cat(
            [high_avg, high_max],
            dim=1
        )

        high_weight = self.high_spectral_att(
            high_descriptor
        )

        A_H = A_H * (1.0 + high_weight)

        A_enhanced = (
            A_L +
            A_M +
            A_H
        )

        F_enhanced = torch.polar(
            A_enhanced,
            phase
        )

        F_enhanced = torch.fft.ifftshift(
            F_enhanced,
            dim=(-2, -1)
        )

        x_freq = torch.fft.ifft2(
            F_enhanced,
            dim=(-2, -1)
        ).real


        x_freq = self.out_proj(x_freq)

        return x_freq


class HorizontalExpert(nn.Module):


    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.dwconv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(1, 3),
            stride=1,
            padding=(0, 1),
            groups=out_channels,
            bias=False
        )

        self.pwconv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.act = nn.GELU()

    def forward(self, x):

        x = self.proj(x)

        residual = x

        x = self.dwconv(x)
        x = self.act(x)
        x = self.pwconv(x)

        return x + residual


class VerticalExpert(nn.Module):


    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.dwconv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(3, 1),
            stride=1,
            padding=(1, 0),
            groups=out_channels,
            bias=False
        )

        self.pwconv = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.act = nn.GELU()

    def forward(self, x):

        x = self.proj(x)

        residual = x

        x = self.dwconv(x)
        x = self.act(x)
        x = self.pwconv(x)

        return x + residual


class GlobalContextExpert(nn.Module):


    def __init__(
        self,
        in_channels,
        out_channels,
        reduction=4
    ):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        hidden = max(
            out_channels // reduction,
            4
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.context = nn.Sequential(
            nn.Conv2d(
                out_channels,
                hidden,
                kernel_size=1,
                bias=True
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden,
                out_channels,
                kernel_size=1,
                bias=True
            ),
            nn.Sigmoid()
        )

        self.spatial = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=7,
            stride=1,
            padding=3,
            groups=out_channels,
            bias=False
        )

        self.out_proj = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

    def forward(self, x):

        x = self.proj(x)

        context = self.global_pool(x)

        context = self.context(
            context
        )

        x_global = x * context

        x_spatial = self.spatial(x)

        out = (
            x_global
            +
            x_spatial
        )

        out = self.out_proj(out)

        return out


class GatedExpert(nn.Module):


    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size=1,
            bias=False
        )

        self.dwconv = nn.Conv2d(
            out_channels * 2,
            out_channels * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=out_channels * 2,
            bias=False
        )

        self.out_proj = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

    def forward(self, x):

        x = self.proj(x)

        x = self.dwconv(x)

        feature, gate = torch.chunk(
            x,
            chunks=2,
            dim=1
        )

        gate = torch.sigmoid(gate)

        out = feature * gate

        out = self.out_proj(out)

        return out


class DamageDirectionRouter(nn.Module):


    def __init__(
        self,
        dim,
        reduction=4,
        router_stride=1
    ):
        super().__init__()

        router_dim = max(
            dim // reduction,
            16
        )

        self.router_stride = router_stride

        self.feature_proj = nn.Sequential(

            nn.Conv2d(
                dim,
                router_dim,
                kernel_size=1,
                bias=False
            ),

            nn.GELU()
        )

        self.direction_router = nn.Sequential(

            nn.Conv2d(
                2,
                8,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.GELU(),

            nn.Conv2d(
                8,
                2,
                kernel_size=1,
                bias=True
            )
        )

        router_input_dim = (
            router_dim
            + 1
            + 1
            + 1
            + 1
        )

        self.content_router = nn.Sequential(

            nn.Conv2d(
                router_input_dim,
                router_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.GELU(),

            nn.Conv2d(
                router_dim,
                4,
                kernel_size=1,
                bias=True
            )
        )

        self.prior_alpha = nn.Parameter(
            torch.zeros(1)
        )

        sobel_x = torch.tensor(
            [
                [-1., 0., 1.],
                [-2., 0., 2.],
                [-1., 0., 1.]
            ],
            dtype=torch.float32
        )

        sobel_y = torch.tensor(
            [
                [-1., -2., -1.],
                [0.,   0.,  0.],
                [1.,   2.,  1.]
            ],
            dtype=torch.float32
        )

        self.register_buffer(
            "sobel_x",
            sobel_x.reshape(
                1, 1, 3, 3
            )
        )

        self.register_buffer(
            "sobel_y",
            sobel_y.reshape(
                1, 1, 3, 3
            )
        )

    def forward(
        self,
        x,
        mask,
        dist_map
    ):

        B, C, H, W = x.shape

        if self.router_stride > 1:

            x_r = F.avg_pool2d(
                x,
                kernel_size=self.router_stride,
                stride=self.router_stride
            )

            mask_r = F.interpolate(
                mask,
                size=x_r.shape[-2:],
                mode="nearest"
            )

            dist_r = F.interpolate(
                dist_map,
                size=x_r.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        else:

            x_r = x
            mask_r = mask
            dist_r = dist_map

        feature = self.feature_proj(
            x_r
        )

        structure = x_r.mean(
            dim=1,
            keepdim=True
        )

        gx = F.conv2d(
            structure,
            self.sobel_x,
            padding=1
        )

        gy = F.conv2d(
            structure,
            self.sobel_y,
            padding=1
        )

        gx = torch.abs(gx)
        gy = torch.abs(gy)

        grad_sum = (
            gx
            + gy
            + 1e-6
        )

        gx_n = gx / grad_sum
        gy_n = gy / grad_sum

        direction_input = torch.cat(
            [
                gx_n,
                gy_n
            ],
            dim=1
        )

        direction_logits = (
            self.direction_router(
                direction_input
            )
        )

        direction_prob = F.softmax(
            direction_logits,
            dim=1
        )

        p_h = direction_prob[:, 0:1]
        p_v = direction_prob[:, 1:2]

        direction_conf = torch.abs(
            gx_n - gy_n
        )

        dist_r = torch.clamp(
            dist_r,
            min=0.0,
            max=1.0
        )

        local_conf = (
            1.0 - dist_r
        )

        global_conf = (
            dist_r
        )


        prior_h = (
            local_conf
            * direction_conf
            * p_h
        )

        prior_v = (
            local_conf
            * direction_conf
            * p_v
        )

        prior_g = global_conf

        prior_a = (
            local_conf
            * (1.0 - direction_conf)
        )

        spatial_prior = torch.cat(
            [
                prior_h,
                prior_v,
                prior_g,
                prior_a
            ],
            dim=1
        )

        spatial_prior = (
            spatial_prior
            * mask_r
        )

        router_input = torch.cat(
            [
                feature,
                mask_r,
                dist_r,
                gx_n,
                gy_n
            ],
            dim=1
        )

        content_logits = (
            self.content_router(
                router_input
            )
        )

        alpha = (
            2.0
            * torch.sigmoid(
                self.prior_alpha
            )
        )

        logits = (
            content_logits
            +
            alpha
            * spatial_prior
        )

        weights = F.softmax(
            logits,
            dim=1
        )

        if self.router_stride > 1:

            weights = F.interpolate(
                weights,
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )

            weights = (
                weights
                /
                (
                    weights.sum(
                        dim=1,
                        keepdim=True
                    )
                    + 1e-6
                )
            )

        return weights


class SpatialBranch(nn.Module):


    def __init__(
        self,
        dim,
        reduction=4,
        router_stride=1
    ):
        super().__init__()

        assert dim % 4 == 0, \
            "dim should be divisible by 4."

        self.dim = dim

        expert_dim = (
            dim // 4
        )

        self.horizontal_expert = (
            HorizontalExpert(
                in_channels=dim,
                out_channels=expert_dim
            )
        )

        self.vertical_expert = (
            VerticalExpert(
                in_channels=dim,
                out_channels=expert_dim
            )
        )

        self.global_expert = (
            GlobalContextExpert(
                in_channels=dim,
                out_channels=expert_dim,
                reduction=reduction
            )
        )

        self.gated_expert = (
            GatedExpert(
                in_channels=dim,
                out_channels=expert_dim
            )
        )

        self.router = DamageDirectionRouter(
            dim=dim,
            reduction=reduction,
            router_stride=router_stride
        )

        self.out_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
            bias=False
        )

    def forward(
        self,
        x,
        mask,
        dist_map
    ):

        B, C, H, W = x.shape

        if mask.shape[-2:] != (H, W):

            mask = F.interpolate(
                mask.float(),
                size=(H, W),
                mode="nearest"
            )

        if dist_map.shape[-2:] != (H, W):

            dist_map = F.interpolate(
                dist_map.float(),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        f_h = self.horizontal_expert(x)

        f_v = self.vertical_expert(x)

        f_g = self.global_expert(x)

        f_a = self.gated_expert(x)


        weights = self.router(
            x=x,
            mask=mask,
            dist_map=dist_map
        )

        w_h = weights[:, 0:1]
        w_v = weights[:, 1:2]
        w_g = weights[:, 2:3]
        w_a = weights[:, 3:4]

        f_h = (
            f_h
            * w_h
        )

        f_v = (
            f_v
            * w_v
        )

        f_g = (
            f_g
            * w_g
        )

        f_a = (
            f_a
            * w_a
        )

        out = torch.cat(
            [
                f_h,
                f_v,
                f_g,
                f_a
            ],
            dim=1
        )

        out = self.out_proj(
            out
        )

        out = (
            x
            + out
        )

        return out


class FrequencySpatialGatedFusion(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Conv2d(
                dim * 2,
                dim,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        self.out_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1
        )

    def forward(
        self,
        x_freq,
        x_spatial
    ):


        fusion_input = torch.cat(
            [x_freq, x_spatial],
            dim=1
        )

        gate = self.gate(
            fusion_input
        )

        x_fused = (
            gate * x_freq
            +
            (1.0 - gate) * x_spatial
        )

        x_fused = self.out_proj(
            x_fused
        )

        return x_fused


class CNN_GSSM_Residual(nn.Module):


    def __init__(
        self,
        dim,
        d_state=8,
        num_radial_bins=16
    ):
        super().__init__()

        self.dim = dim
        self.d_state = d_state

        self.fft_branch = AdaptiveFFTBranch(
            dim=dim,
            num_radial_bins=num_radial_bins
        )

        self.spatial_branch = SpatialBranch(
            dim=dim
        )

        self.fusion = FrequencySpatialGatedFusion(
            dim=dim
        )


        self.global_proj = nn.Linear(
            dim,
            d_state
        )

        self.gate = nn.Linear(
            dim,
            d_state
        )

        self.gssm = GSSM(
            dim=dim,
            d_state=d_state
        )

    def forward(self, x,mask,dist_map):

        B, C, H, W = x.shape

        identity = x

        x_freq = self.fft_branch(x)


        x_spatial = self.spatial_branch(x,mask,dist_map)


        x_global = self.fusion(
            x_freq,
            x_spatial
        )


        global_seq = x_global.flatten(
            2
        ).transpose(
            1,
            2
        ).contiguous()


        global_x = self.global_proj(
            global_seq.mean(
                dim=1,
                keepdim=True
            )
        ).permute(
            0,
            2,
            1
        ).contiguous()


        global_gate = torch.sigmoid(
            self.gate(global_seq)
        ).permute(
            0,
            2,
            1
        ).contiguous()


        global_weight = (
            global_gate *
            global_x
        ).unsqueeze(1)


        gssm_out = self.gssm(
            x,
            global_weight
        )


        out = identity + gssm_out

        return out


class MaskAwareScharr(nn.Module):

    def __init__(self):
        super().__init__()

        kernel_x = torch.tensor(
            [
                [-3.0, 0.0, 3.0],
                [-10.0, 0.0, 10.0],
                [-3.0, 0.0, 3.0]
            ],
            dtype=torch.float32
        )

        kernel_y = torch.tensor(
            [
                [-3.0, -10.0, -3.0],
                [0.0, 0.0, 0.0],
                [3.0, 10.0, 3.0]
            ],
            dtype=torch.float32
        )

        kernel_x = kernel_x.view(
            1, 1, 3, 3
        )

        kernel_y = kernel_y.view(
            1, 1, 3, 3
        )

        self.register_buffer(
            "kernel_x",
            kernel_x
        )

        self.register_buffer(
            "kernel_y",
            kernel_y
        )


    def forward(self, image, mask):


        mask = mask.float()

        mask = (mask > 0.5).float()


        if image.shape[1] == 3:

            gray = (
                0.299 * image[:, 0:1]
                +
                0.587 * image[:, 1:2]
                +
                0.114 * image[:, 2:3]
            )

        else:
            gray = image


        gx = F.conv2d(
            gray,
            self.kernel_x,
            padding=1
        )

        gy = F.conv2d(
            gray,
            self.kernel_y,
            padding=1
        )


        gx = torch.abs(gx)
        gy = torch.abs(gy)


        dilated_mask = F.max_pool2d(
            mask,
            kernel_size=3,
            stride=1,
            padding=1
        )


        valid_region = (
            1.0 - dilated_mask
        )


        gx = gx * valid_region
        gy = gy * valid_region


        hf = torch.cat(
            [gx, gy],
            dim=1
        )

        return hf


class HFSpatialAdaINZero(nn.Module):
    def __init__(self, channels, scale):
        super().__init__()

        self.unshuffle = nn.PixelUnshuffle(scale)

        in_channels = 2 * scale * scale

        self.to_gamma_beta = nn.Conv2d(
            in_channels,
            channels * 2,
            kernel_size=1
        )

        self.alpha = nn.Parameter(
            torch.zeros(1, channels, 1, 1)
        )

    def forward(self, x, hf):


        h = self.unshuffle(hf)

        params = self.to_gamma_beta(h)

        gamma, beta = torch.chunk(
            params,
            chunks=2,
            dim=1
        )

        mean = x.mean(
            dim=(2, 3),
            keepdim=True
        )

        var = x.var(
            dim=(2, 3),
            keepdim=True,
            unbiased=False
        )

        x_norm = (
            x - mean
        ) / torch.sqrt(
            var + 1e-5
        )

        x_mod = (
            (1.0 + gamma) * x_norm
            + beta
        )

        out = (
            x
            +
            self.alpha * x_mod
        )

        return out


class MPDDownsample(nn.Module):


    def __init__(self, n_feat):
        super().__init__()


        self.feature_proj = nn.Conv2d(
            n_feat,
            n_feat // 2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.pixel_unshuffle = nn.PixelUnshuffle(2)


        self.proj = nn.Conv2d(
            n_feat * 4,
            n_feat * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=n_feat * 2,
            bias=False
        )


    def forward(self, x, mask):


        out = self.feature_proj(x)

        out = self.pixel_unshuffle(out)


        mask_unshuffle = self.pixel_unshuffle(mask)


        B, C2, H, W = out.shape


        channel_idx = torch.arange(
            C2,
            device=x.device
        ) % 4

        mask_expand = mask_unshuffle[
            :,
            channel_idx,
            :,
            :
        ]


        t = torch.stack(
            [out, mask_expand],
            dim=2
        )

        t = t.flatten(
            1,
            2
        )


        out = self.proj(t)


        mask_out = F.max_pool2d(
            mask,
            kernel_size=2,
            stride=2
        )

        return out, mask_out


class MaskedAutoencoderViT2(nn.Module):


    def __init__(self,init=True):

        super().__init__()

        self.caml_encoder0 = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=7,
                stride=1,
                padding=3
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )

        self.caml_encoder1 = MPDDownsample(
            n_feat=64
        )

        self.caml_encoder1_norm = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )

        self.caml_encoder2 = MPDDownsample(
            n_feat=128
        )

        self.caml_encoder2_norm = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ReLU(True)
        )


        self.mask_aware_scharr = MaskAwareScharr()


        self.hf_adain_zero1 = HFSpatialAdaINZero(
            channels=128,
            scale=2
        )

        self.hf_adain_zero2 = HFSpatialAdaINZero(
            channels=256,
            scale=4
        )


        self.caml_gssm0 = CNN_GSSM_Residual(
            dim=64,
            d_state=8
        )

        self.caml_gssm1 = CNN_GSSM_Residual(
            dim=128,
            d_state=8
        )

        self.caml_gssm2 = CNN_GSSM_Residual(
            dim=256,
            d_state=8
        )


        self.strm = Estimate_ResBlock1(
            block_cls=Estimate_ResnetBlock,
            dim=256,
            descriptor_dim=64,
            coord_dim=32,
            topk=16,
            query_chunk_size=256,
            temperature=0.1,
        )


        self.caml_decoder_s2_1 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(True))

        self.caml_decoder_s2_2 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True))

        self.caml_decoder_s2_3 = nn.Sequential(nn.Conv2d(in_channels=64, out_channels=3, kernel_size=7, stride=1, padding=3))


        self.caml_decoder_gssm1 = CNN_GSSM_Residual(dim=128, d_state=8)
        self.caml_decoder_gssm2 = CNN_GSSM_Residual(dim=64, d_state=8)


        if init:
            self.initialize_weights()


    def initialize_weights(self):
        print("initailize.........")

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, imgs,mask,mask_image_256,dist_map,mask_ratio=0.75):


        mask_256=mask


        hf_prior = self.mask_aware_scharr(
            mask_image_256,
            mask_256
        )


        caml_e1 = self.caml_encoder0(
            mask_image_256
        )

        caml_e1 = self.caml_gssm0(
            caml_e1,mask,dist_map
        )


        caml_e2, mask_e2 = self.caml_encoder1(
            caml_e1,
            mask_256
        )

        caml_e2 = self.caml_encoder1_norm(
            caml_e2
        )


        caml_e2 = self.hf_adain_zero1(
            caml_e2,
            hf_prior
        )


        caml_e2 = self.caml_gssm1(
            caml_e2,mask,dist_map
        )


        caml_e3, mask_e3 = self.caml_encoder2(
            caml_e2,
            mask_e2
        )

        caml_e3 = self.caml_encoder2_norm(
            caml_e3
        )


        caml_e3 = self.hf_adain_zero2(
            caml_e3,
            hf_prior
        )


        caml_e3 = self.caml_gssm2(
            caml_e3,mask,dist_map
        )

        mid_s2 = self.strm(caml_e3,mask_256)

        decoder_s2_1 = self.caml_decoder_s2_1(mid_s2)

        decoder_s2_1 = self.caml_decoder_gssm1(decoder_s2_1,mask,dist_map)

        decoder_s2_2 = self.caml_decoder_s2_2(decoder_s2_1)

        decoder_s2_2 = self.caml_decoder_gssm2(decoder_s2_2,mask,dist_map)

        x_pred = self.caml_decoder_s2_3(decoder_s2_2)

        return imgs,x_pred,mask_256
