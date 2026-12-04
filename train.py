import argparse
import datetime
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from tinet_model.dataset import ImgMaskDataset
from tinet_model.util import misc
from tinet_model.util.misc import NativeScalerWithGradNormCount as NativeScaler
from tinet_model.engine_pretrain import train_one_epoch
from tinet_model.discriminator_model import Discriminator


def get_args_parser():
    parser = argparse.ArgumentParser('TINet training', add_help=False)
    parser.add_argument("--ngpus", default=1, type=int, help="Number of gpus to request on each node")
    parser.add_argument('--batch_size', default=1, type=int,
                        help='Batch size per GPU')
    parser.add_argument('--epochs', default=2000, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    parser.add_argument('--model', default='mae_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=256, type=int,
                        help='images input size')

    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')

    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=1e-4, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    parser.add_argument('--data_path', type=str, default='',
                        help='Indicate where is the training set')

    parser.add_argument('--mask_path', nargs='+',
                        default=[''])

    parser.add_argument('--output_dir', default='./ckpts',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./ckpts',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)


    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')


    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=1, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--distributed', default=False)
    parser.add_argument('--aug', default=False, action='store_true')

    parser.add_argument('--random_mask', default=False, action='store_true',
                        help='Using random mask likes original MAE')

    return parser


def main(args):

    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True


    dataset_train = ImgMaskDataset(args.data_path, mask_path=args.mask_path, is_train=True, mask_rates=[0.4, 0.8, 1.0],
                                   image_size=args.input_size)
    print(dataset_train)

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    if True:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )


    sam_model2 = misc.get_sam_image_encoder_model(type='tinet')
    sam_model2.to(device)

    total_params = sum(p.numel() for p in sam_model2.parameters())
    trainable_params = sum(
        p.numel() for p in sam_model2.parameters()
        if p.requires_grad
    )

    print(f"Total params:     {total_params:,} ({total_params / 1e6:.2f} M)")
    print(f"Trainable params: {trainable_params:,} ({trainable_params / 1e6:.2f} M)")


    sam_model_without_ddp2 = sam_model2


    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)


    param_groups2 = misc.add_weight_decay(sam_model_without_ddp2, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups2, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler2 = NativeScaler()

    stage2_resume = ''

    if stage2_resume == '':
        print("train ...")

    else:
        checkpoint2 = torch.load(stage2_resume, map_location=torch.device('cpu'))
        sam_model_without_ddp2.load_state_dict(checkpoint2['model'], strict=False)

        if 'optimizer' in checkpoint2 and 'epoch' in checkpoint2 and not (hasattr(args, 'eval') and args.eval):
            optimizer.load_state_dict(checkpoint2['optimizer'])
            args.start_epoch = checkpoint2['epoch'] + 1
            if 'scaler' in checkpoint2:
                loss_scaler2.load_state_dict(checkpoint2['scaler'])
            print("With optim & sched!")


    a = optimizer.param_groups[0]['lr']


    dis_model = Discriminator(in_channels=3, use_sigmoid='True')
    dis_model.to(device)

    dis_optimizer = torch.optim.AdamW(
        params=dis_model.parameters(),
        lr=a*0.1,
        betas=(0.9, 0.95)
    )

    stage2_dis_reusme=''
    if stage2_dis_reusme!='':
        if os.path.isfile(stage2_dis_reusme):
            print(f"=> loading checkpoint '{stage2_dis_reusme}'")
            dis_resume_checkpoint = torch.load(stage2_dis_reusme, map_location=device)
            dis_model.load_state_dict(dis_resume_checkpoint['dis_model_state_dict'])
            dis_optimizer.load_state_dict(dis_resume_checkpoint['dis_optimizer_state_dict'])
        else:
            print(f"=> no checkpoint found at '{args.dis_resume}'")


    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        print("train_one_epoch...")
        if sam_model_without_ddp2 is sam_model2:
            print("yes")
        else:
            print("no")
        train_stats = train_one_epoch(
            sam_model2,
            data_loader_train,
            optimizer, device, epoch, loss_scaler2,
            log_writer=log_writer,
            args=args,
            dis_model=dis_model,
            dis_optimizer=dis_optimizer
        )

        if args.output_dir and (epoch % 1 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=sam_model2, model_without_ddp=sam_model_without_ddp2, optimizer=optimizer,
                loss_scaler=loss_scaler2, epoch=epoch)

            dis_checkpoint_path = os.path.join(args.output_dir, f'discriminator_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'dis_model_state_dict': dis_model.state_dict(),
                'dis_optimizer_state_dict': dis_optimizer.state_dict(),
            }, dis_checkpoint_path)
            print(f"Saved discriminator checkpoint to {dis_checkpoint_path}")

        misc.save_model(
            args=args, model=sam_model2, model_without_ddp=sam_model_without_ddp2, optimizer=optimizer,
            loss_scaler=loss_scaler2, epoch=epoch, last=True)

        dis_last_checkpoint_path = os.path.join(args.output_dir, 'discriminator_last.pth')
        torch.save({
            'epoch': epoch,
            'dis_model_state_dict': dis_model.state_dict(),
            'dis_optimizer_state_dict': dis_optimizer.state_dict(),
        }, dis_last_checkpoint_path)
        print(f"Saved discriminator last checkpoint to {dis_last_checkpoint_path}")

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch, }

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
