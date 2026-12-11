# 🎨 TINet

This is the official PyTorch implementation of **TINet**.

## 🛠️ Prerequisites

- Python
- PyTorch
- NVIDIA GPU + CUDA + cuDNN
- Mamba-SSM

## 📂 Datasets

**Image Dataset.** We construct a new Thangka inpainting dataset, named **TkArt**. If you are interested in obtaining the dataset, please contact us via [email](mailto:ynwang@stumail.nwu.edu.cn).

## 📦 Pre-trained Models

| Model | Dataset | Download |
| --- | --- | --- |
| TINet | TkArt | [Link](https://pan.baidu.com/s/1QlRM1IgAs8P7RB6jbEGH9A?pwd=6j17) |

Once released, download the pre-trained model and place it in the `./ckpts` directory as `checkpoint.pth`.

## 🚀 Getting Started

### Training

Prepare two text files containing the paths of training images and irregular masks, respectively. Each line should contain one file path.

Run the following command from the project root:

```bash
python train.py --batch_size 1 --model mae_vit_base_patch16 --mask_ratio 0.75 --epochs 8000 --warmup_epochs 10 --blr 1.5e-4 --weight_decay 0.05 --num_workers 4 --data_path ./train_images.txt --mask_path ./train_masks.txt --output_dir ./ckpts
```

Modify the following parameters as needed:

- `--data_path`: Path to the training image list.
- `--mask_path`: Path to the training mask list.
- `--batch_size`: Training batch size.
- `--epochs`: Number of training epochs.
- `--lr`: Learning rate (default: `1e-4`).
- `--output_dir`: Directory for saving checkpoints.
- `--log_dir`: Directory for saving training logs.

To resume training, specify the generator and discriminator checkpoint paths through `stage2_resume` and `stage2_dis_reusme` in `train.py`.

### Testing

Before testing, modify the following paths in `test.py`:

```python
img_folder = './datasets/test/images'
mask_folder = './datasets/test/masks'
ckpt_root = './ckpts'
save_root = './results'
```

- `img_folder`: Directory of testing images.
- `mask_folder`: Directory of testing masks.
- `ckpt_root`: Directory containing the pre-trained model.
- `save_root`: Directory for saving inpainting results.

Ensure that testing images and masks are in PNG format and paired by sorted filename order. Use images at a resolution of 256 × 256.

Run the following command:

```bash
python test.py
```

## 🙏 Acknowledgements

Some of the code in this repository is borrowed from:

- [PGMamba](https://github.com/ZijunTan/PMGMamba)
- [Mamba](https://github.com/state-spaces/mamba)
- [MAE-FAR](https://github.com/ewrfcas/MAE-FAR)

We sincerely thank the authors for making their code publicly available.

## 📋 To Do List

- [x] Release source code (The core code will be made publicly available upon acceptance.)
- [x] Provide documentation
- [x] Release pre-trained models
