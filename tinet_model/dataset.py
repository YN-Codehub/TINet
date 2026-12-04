import os
import random
from glob import glob
import cv2
import torch
import numpy as np
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as FF
from scipy.ndimage import distance_transform_edt
from tinet_model.data_utils import gauss_kernel, same_padding


class ImgMaskDataset(Dataset):
    def __init__(
        self,
        pt_dataset,
        mask_path=None,
        test_mask_path=None,
        is_train=False,
        mask_rates=None,
        image_size=256,
    ):
        self.is_train = is_train
        self.training = is_train

        self.pt_dataset = pt_dataset

        self.image_size = image_size
        self.eff_size = 1024

        self.mask_rates = mask_rates if mask_rates is not None else [0.5, 1.0]


        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        self.image_id_list = []
        with open(self.pt_dataset) as f:
            for line in f:
                self.image_id_list.append(line.strip())


        if is_train:
            if len(mask_path) > 1:
                self.irregular_mask_list = []
                with open(mask_path[0]) as f:
                    for line in f:
                        self.irregular_mask_list.append(line.strip())
                self.irregular_mask_list = sorted(
                    self.irregular_mask_list,
                    key=lambda x: x.split('/')[-1]
                )

                self.segment_mask_list = []
                with open(mask_path[1]) as f:
                    for line in f:
                        self.segment_mask_list.append(line.strip())
                self.segment_mask_list = sorted(
                    self.segment_mask_list,
                    key=lambda x: x.split('/')[-1]
                )
            else:
                total_masks = []
                with open(mask_path[0]) as f:
                    for line in f:
                        total_masks.append(line.strip())

                random.shuffle(total_masks)
                self.irregular_mask_list = total_masks[:len(total_masks) // 2]
                self.segment_mask_list = total_masks[len(total_masks) // 2:]
        else:
            self.mask_list = glob(test_mask_path + '/*')
            self.mask_list = sorted(self.mask_list, key=lambda x: x.split('/')[-1])

    def __len__(self):
        return len(self.image_id_list)

    def load_mask(self, index):
        if self.training is False:
            mask_path = self.mask_list[index % len(self.mask_list)]
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            rdv = random.random()
            if rdv < self.mask_rates[0]:
                mask_index = random.randint(0, len(self.irregular_mask_list) - 1)
                mask_path = self.irregular_mask_list[mask_index]
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            else:
                mask_index = random.randint(0, len(self.segment_mask_list) - 1)
                mask_path = self.segment_mask_list[mask_index]
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        mask = (mask > 127).astype(np.uint8) * 255
        return mask

    def to_tensor(self, img, norm=False):
        img_t = F.to_tensor(img).float()

        if norm:
            img_t = F.normalize(img_t, mean=self.mean, std=self.std)

        return img_t

    def resize_pil_to_tensor(self, img_pil, size, norm=False):
        img_pil = F.resize(
            img_pil,
            [size, size],
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
        img_t = F.to_tensor(img_pil).float()

        if norm:
            img_t = F.normalize(img_t, mean=self.mean, std=self.std)

        return img_t

    def resize_mask_to_tensor(self, mask_np, size):
        mask_resized = cv2.resize(
            mask_np,
            (size, size),
            interpolation=cv2.INTER_NEAREST
        )
        mask_resized = (mask_resized > 127).astype(np.uint8) * 255
        mask_t = self.to_tensor(mask_resized, norm=False)
        return mask_t

    def __getitem__(self, idx):
        selected_img_name = self.image_id_list[idx]

        img = cv2.imread(selected_img_name)

        while img is None:
            print('Bad image {}...'.format(selected_img_name))
            idx = random.randint(0, len(self.image_id_list) - 1)
            selected_img_name = self.image_id_list[idx]
            img = cv2.imread(selected_img_name)


        img = img[:, :, ::-1]
        img_pil = Image.fromarray(img).convert('RGB')


        mask_np = self.load_mask(idx)


        if self.training is True:
            if random.random() < 0.5:
                img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

                mask_np = mask_np[:, ::-1].copy()


        mask = self.resize_mask_to_tensor(mask_np, self.image_size)


        mask_for_dist = mask.squeeze(0).cpu().numpy()


        mask_for_dist = (
                mask_for_dist > 0.5
        ).astype(np.uint8)


        dist_np = distance_transform_edt(
            mask_for_dist
        ).astype(np.float32)


        max_dist = dist_np.max()

        if max_dist > 0:
            dist_np = dist_np / max_dist


        dist_map = torch.from_numpy(
            dist_np
        ).unsqueeze(0).float()


        img_256_raw = self.resize_pil_to_tensor(
            img_pil,
            self.image_size,
            norm=False
        )


        img_256 = F.normalize(
            img_256_raw,
            mean=self.mean,
            std=self.std
        )


        input_data_256 = img_256 * (1.0 - mask)


        meta = {

            'img': img_256,


            'mask': mask,


            'mask_image': input_data_256,

            'dist_map':dist_map,


            'name': os.path.basename(selected_img_name),
        }

        return meta

    def priority_mask(self, mask, hsize=15, sigma=1 / 40, iters=4):
        mask = mask[:, :, :, np.newaxis].permute(0, 3, 1, 2)
        kernel = gauss_kernel(hsize, sigma)
        kernel = torch.from_numpy(kernel).permute(2, 3, 0, 1)

        init = 1 - mask
        mask_priority = torch.ones(mask.shape)

        for i in range(iters):
            init = same_padding(init, [hsize, hsize], [1, 1], [1, 1])
            mask_priority = FF.conv2d(init, kernel, stride=1)
            mask_priority = mask_priority * mask
            init = mask_priority + (1 - mask)

        return mask_priority
