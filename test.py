import os
import cv2
import torch
import numpy as np
from tinet_model.util import misc
from scipy.ndimage import distance_transform_edt


imagenet_mean = np.array([0.485, 0.456, 0.406])


imagenet_std = np.array([0.229, 0.224, 0.225])


def build_dist_map(mask):

    mask_bin = (
        mask > 0.5
    ).astype(np.uint8)

    dist_map = distance_transform_edt(
        mask_bin
    ).astype(np.float32)

    max_dist = dist_map.max()

    if max_dist > 0:
        dist_map = (
            dist_map
            / max_dist
        )

    return dist_map


def save_rgb_from_imagenet_norm(tensor, path):
    if tensor.ndim == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().permute(1,2,0).numpy()
    img = np.clip((img * imagenet_std + imagenet_mean) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, img[:, :, ::-1])


def prepare_model(chkpt_dir):

    model2 = misc.get_sam_image_encoder_model(type='tinet')
    checkpoint2 = torch.load(chkpt_dir,map_location='cpu')
    msg2 = model2.load_state_dict(checkpoint2['model'], strict=False)
    print(f"Loaded checkpoint: {chkpt_dir}")
    print(msg2)


    return model2


def run_one_image(img, mask, dist_map,model2, save_dir, maskimg_save_dir, img_name, epoch):

    x = torch.tensor(
        img,
        dtype=torch.float32
    ).to('cuda:0')

    x = x.unsqueeze(0)
    x = torch.einsum('nhwc->nchw', x)

    mask = torch.tensor(
        mask,
        dtype=torch.float32
    ).to('cuda:0')

    mask = mask.reshape(
        1,
        1,
        mask.shape[0],
        mask.shape[1]
    )

    mask = (mask > 0.5).float()

    dist_map = torch.tensor(
        dist_map,
        dtype=torch.float32
    ).to('cuda:0')

    dist_map = dist_map.reshape(
        1,
        1,
        dist_map.shape[0],
        dist_map.shape[1]
    )

    dist_map = torch.clamp(
        dist_map,
        0.0,
        1.0
    )

    mask_image_256 = x * (1.0 - mask)

    maskimg_path = os.path.join(
        maskimg_save_dir,
        f"{img_name}.png"
    )

    save_rgb_from_imagenet_norm(
        mask_image_256.detach(),
        maskimg_path
    )

    with torch.no_grad():
        imgs, pred, mask = model2(
            x,
            mask,
            mask_image_256,
            dist_map,
            mask_ratio=0.75
        )


    pred = x * (1.0 - mask) + pred * mask
    pred_res = pred.cpu()

    out_path = os.path.join(
        save_dir,
        f"{img_name}.png"
    )

    save_rgb_from_imagenet_norm(
        pred_res.detach(),
        out_path
    )


if __name__ == '__main__':
    img_folder = ''
    mask_folder = ''
    ckpt_root = ''
    save_root = ''

    img_paths = sorted([os.path.join(img_folder, f) for f in os.listdir(img_folder) if f.endswith('.png')])
    mask_paths = sorted([os.path.join(mask_folder, f) for f in os.listdir(mask_folder) if f.endswith('.png')])

    for epoch in [1]:
        chkpt_dir = os.path.join(ckpt_root, f'checkpoint.pth')

        save_dir = os.path.join(save_root, f'{epoch}_res')
        os.makedirs(save_dir, exist_ok=True)

        maskimg_save_dir = os.path.join(
            save_root,
            f'{epoch}_maskimg'
        )
        os.makedirs(maskimg_save_dir, exist_ok=True)

        model2 = prepare_model(chkpt_dir)
        model2 = model2.to('cuda:0')
        model2.eval()

        for idx, (img_path, mask_path) in enumerate(zip(img_paths, mask_paths)):

            img = cv2.imread(img_path)[:, :, ::-1]
            img = np.array(img) / 255.
            img = (img - imagenet_mean) / imagenet_std

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(
                mask,
                (256, 256),
                interpolation=cv2.INTER_NEAREST
            )
            mask = mask / 255.

            dist_map = build_dist_map(mask)

            img_name = os.path.splitext(
                os.path.basename(img_path)
            )[0]

            run_one_image(
                img,
                mask,
                dist_map,
                model2,
                save_dir,
                maskimg_save_dir,
                img_name,
                epoch
            )

            if (idx + 1) % 50 == 0:
                print(
                    f"[Epoch {epoch}] "
                    f"Processed {idx + 1}/{len(img_paths)} images"
                )
