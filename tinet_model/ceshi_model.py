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

    

    def forward(self, x):
        # The source code will be made publicly available upon acceptance.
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

        # The source code will be made publicly available upon acceptance.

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
    # The source code will be made publicly available upon acceptance.


class DamageDirectionRouter(nn.Module):

    # The source code will be made publicly available upon acceptance.

class SpatialBranch(nn.Module):


   # The source code will be made publicly available upon acceptance.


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
