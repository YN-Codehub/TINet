import math
import torch
from torch import nn
from torch.nn import functional as F


class JointPositionTextureAggregation(nn.Module):

    def __init__(
        self,
        dim=256,
        descriptor_dim=64,
        coord_dim=32,
        topk=16,
        query_chunk_size=256,
        temperature=0.1,
        position_init=0.1,
        patch_size=3,
        patch_stride=2,
        patch_padding=1,
    ):
        super().__init__()

        if min(
            dim,
            descriptor_dim,
            coord_dim,
            topk,
            query_chunk_size,
            patch_size,
            patch_stride,
        ) < 1:
            raise ValueError(
                "Dimensions, topk, patch size and stride must be positive."
            )

        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        if not 0 < position_init < 1:
            raise ValueError(
                "position_init must lie strictly between 0 and 1."
            )

        self.dim = dim
        self.descriptor_dim = descriptor_dim
        self.topk = topk
        self.query_chunk_size = query_chunk_size
        self.temperature = temperature

        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.patch_padding = patch_padding

        patch_dim = dim * patch_size * patch_size


        self.patch_encoder = nn.Sequential(
            nn.Linear(patch_dim, descriptor_dim),
            nn.GELU(),
            nn.Linear(descriptor_dim, descriptor_dim),
        )


        self.position_encoder = nn.Sequential(
            nn.Linear(3, coord_dim),
            nn.GELU(),
            nn.Linear(coord_dim, coord_dim),
        )


        self.joint_encoder = nn.Sequential(
            nn.Linear(descriptor_dim + coord_dim, descriptor_dim),
            nn.GELU(),
            nn.Linear(descriptor_dim, descriptor_dim),
        )


        self.position_logit = nn.Parameter(
            torch.tensor(
                math.log(position_init / (1.0 - position_init)),
                dtype=torch.float32,
            )
        )


        self.value_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
            bias=False,
        )


        self.out_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
            bias=False,
        )

        self.gate = nn.Sequential(
            nn.Conv2d(
                2 * dim,
                max(dim // 4, 1),
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                max(dim // 4, 1),
                1,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

        nn.init.constant_(self.gate[-2].bias, -2.0)


    @staticmethod
    def resize_mask(mask, size):
        mask = (mask > 0).float()

        if mask.shape[-2:] != tuple(size):
            pooled_size = (
                min(mask.shape[-2], size[0]),
                min(mask.shape[-1], size[1]),
            )

            mask = F.adaptive_max_pool2d(
                mask,
                pooled_size,
            )

            if mask.shape[-2:] != tuple(size):
                mask = F.interpolate(
                    mask,
                    size=size,
                    mode="nearest",
                )

        return mask


    def get_patch_grid_size(self, h, w):
        k = self.patch_size
        s = self.patch_stride
        p = self.patch_padding

        h_patch = (h + 2 * p - k) // s + 1
        w_patch = (w + 2 * p - k) // s + 1

        return h_patch, w_patch


    def make_patch_center_positions(
        self,
        h,
        w,
        device,
    ):

        h_patch, w_patch = self.get_patch_grid_size(h, w)

        k = self.patch_size
        s = self.patch_stride
        p = self.patch_padding


        center_y = (
            torch.arange(
                h_patch,
                device=device,
                dtype=torch.float32,
            )
            * s
            - p
            + (k - 1) / 2.0
        )

        center_x = (
            torch.arange(
                w_patch,
                device=device,
                dtype=torch.float32,
            )
            * s
            - p
            + (k - 1) / 2.0
        )


        if h > 1:
            center_y = 2.0 * center_y / (h - 1) - 1.0
        else:
            center_y = torch.zeros_like(center_y)

        if w > 1:
            center_x = 2.0 * center_x / (w - 1) - 1.0
        else:
            center_x = torch.zeros_like(center_x)

        yy, xx = torch.meshgrid(
            center_y,
            center_x,
            indexing="ij",
        )

        radius = (
            torch.sqrt(
                xx.square() + yy.square()
            )
            / math.sqrt(2.0)
        )

        positions = torch.stack(
            (xx, yy, radius),
            dim=-1,
        )

        return positions.reshape(-1, 3)


    def forward(self, x, mask):

        if x.ndim != 4 or x.shape[1] != self.dim:
            raise ValueError(
                "x must have shape [B, dim, H, W]."
            )

        b, c, h, w = x.shape

        if mask.ndim != 4 or mask.shape[:2] != (b, 1):
            raise ValueError(
                "mask must have shape [B, 1, Hm, Wm]."
            )


        mask = self.resize_mask(
            mask.to(x.device),
            (h, w),
        )

        k = self.patch_size
        s = self.patch_stride
        p = self.patch_padding

        h_patch, w_patch = self.get_patch_grid_size(
            h,
            w,
        )

        num_patches = h_patch * w_patch


        patches = F.unfold(
            x,
            kernel_size=k,
            stride=s,
            padding=p,
        ).transpose(1, 2)


        desc = self.patch_encoder(
            patches
        )


        positions = self.make_patch_center_positions(
            h,
            w,
            x.device,
        )

        position_features = self.position_encoder(
            positions.to(
                dtype=self.position_encoder[0].weight.dtype
            )
        )


        position_features = (
            position_features
            .unsqueeze(0)
            .expand(b, -1, -1)
        )


        joint_input = torch.cat(
            (
                desc,
                position_features.to(desc.dtype),
            ),
            dim=-1,
        )

        joint_delta = self.joint_encoder(
            joint_input
        )

        strength = torch.sigmoid(
            self.position_logit.float()
        )


        normalized = F.normalize(
            desc.float()
            + strength * joint_delta.float(),
            dim=-1,
            eps=1e-6,
        )


        mask_patches = F.unfold(
            mask,
            kernel_size=k,
            stride=s,
            padding=p,
        )


        patch_mask = (
            mask_patches.amax(dim=1) > 0
        )


        value_map = self.value_proj(x)


        value_patches = F.unfold(
            value_map,
            kernel_size=k,
            stride=s,
            padding=p,
        )


        value_patches = value_patches.transpose(
            1,
            2,
        )

        patch_dim = c * k * k

        reference_patches = []


        for batch_id in range(b):


            query_ids = torch.nonzero(
                patch_mask[batch_id],
                as_tuple=True,
            )[0]


            source_ids = torch.nonzero(
                ~patch_mask[batch_id],
                as_tuple=True,
            )[0]

            reference = value_patches.new_zeros(
                num_patches,
                patch_dim,
            )

            if (
                query_ids.numel() == 0
                or source_ids.numel() == 0
            ):
                reference_patches.append(
                    reference
                )
                continue

            topk = min(
                self.topk,
                source_ids.numel(),
            )


            keys = normalized[
                batch_id,
                source_ids,
            ]


            source_values = value_patches[
                batch_id,
                source_ids,
            ]

            chunks = []


            for start in range(
                0,
                query_ids.numel(),
                self.query_chunk_size,
            ):
                ids = query_ids[
                    start:
                    start + self.query_chunk_size
                ]


                queries = normalized[
                    batch_id,
                    ids,
                ]


                with torch.no_grad(), torch.autocast(
                    device_type=x.device.type,
                    enabled=False,
                ):
                    similarity = (
                        queries
                        @ keys.transpose(0, 1)
                    )

                    indices = similarity.topk(
                        topk,
                        dim=-1,
                    ).indices

                    del similarity


                with torch.autocast(
                    device_type=x.device.type,
                    enabled=False,
                ):
                    selected_keys = keys[
                        indices
                    ]

                    joint_scores = (
                        queries[:, None, :]
                        * selected_keys
                    ).sum(dim=-1)


                scores = (
                    joint_scores
                    / self.temperature
                )

                weights = F.softmax(
                    scores,
                    dim=-1,
                )


                selected_values = source_values[
                    indices
                ]


                aggregated = (
                    weights[..., None]
                    * selected_values.float()
                ).sum(dim=1)


                chunks.append(
                    aggregated.to(
                        value_patches.dtype
                    )
                )


            reference = reference.index_copy(
                0,
                query_ids,
                torch.cat(
                    chunks,
                    dim=0,
                ),
            )

            reference_patches.append(
                reference
            )


        reference_patches = torch.stack(
            reference_patches,
            dim=0,
        )


        reference_fold = F.fold(
            reference_patches.transpose(1, 2),
            output_size=(h, w),
            kernel_size=k,
            stride=s,
            padding=p,
        )


        query_indicator = patch_mask.float()


        overlap_patches = (
            query_indicator[:, None, :]
            .expand(
                -1,
                k * k,
                -1,
            )
        )


        overlap_count = F.fold(
            overlap_patches,
            output_size=(h, w),
            kernel_size=k,
            stride=s,
            padding=p,
        )


        reference = (
            reference_fold
            / overlap_count.clamp_min(1.0)
        )


        gate = self.gate(
            torch.cat(
                (x, reference),
                dim=1,
            )
        )


        delta = (
            gate
            * self.out_proj(reference)
            * mask.to(reference.dtype)
        )

        return delta.to(x.dtype)


class Estimate_ResBlock1(nn.Module):
    def __init__(self, block_cls=None, dim=256, descriptor_dim=64,
                 coord_dim=32, topk=16, query_chunk_size=256,
                 temperature=0.1, position_init=0.1):
        super().__init__()
        if block_cls is None:
            block_cls = globals().get('Estimate_ResnetBlock')
        if block_cls is None:
            raise ValueError(
                '请传入 block_cls=Estimate_ResnetBlock，或将本代码复制到原 CB 定义所在文件。'
            )
        self.block1 = block_cls(dim=dim, dilation=1)
        self.block2 = block_cls(dim=dim, dilation=1)
        self.block3 = block_cls(dim=dim, dilation=2)
        self.block4 = block_cls(dim=dim, dilation=4)
        self.strm = JointPositionTextureAggregation(
            dim=dim, descriptor_dim=descriptor_dim, coord_dim=coord_dim,
            topk=topk, query_chunk_size=query_chunk_size,
            temperature=temperature, position_init=position_init,
        )
        self.block5 = block_cls(dim=dim, dilation=6)
        self.block6 = block_cls(dim=dim, dilation=8)
        self.block7 = block_cls(dim=dim, dilation=1)
        self.block8 = block_cls(dim=dim, dilation=1)

    def resize_mask(self, mask, h, w):
        return self.strm.resize_mask(mask, (h, w))

    def forward(self, x, mask):
        mask_mid = self.resize_mask(mask, *x.shape[-2:])
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x + self.strm(x, mask_mid)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        return self.block8(x)
