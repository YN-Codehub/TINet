import math
import os
import sys
from typing import Iterable
import cv2
import numpy as np
import torch
import torch.nn as nn
import tinet_model.util.misc as misc
from tinet_model.loss import AdversarialLoss
from tinet_model.loss import PerceptualLoss
from tinet_model.loss import StyleLoss


def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def train_one_epoch(model: torch.nn.Module,


                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,
                    args=None,

                    dis_model=None,
                    dis_optimizer=None
                    ):

    model.train(True)


    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    print("accum_iter:",accum_iter)


    first = True

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))


    adversarial_loss = AdversarialLoss(type="nsgan")
    perceptual_loss = PerceptualLoss()
    style_loss = StyleLoss()
    l1_loss = nn.L1Loss()

    criterion = nn.BCELoss()


    for data_iter_step, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        optimizer.zero_grad()
        dis_optimizer.zero_grad()

        for k in samples:

            if type(samples[k]) is torch.Tensor:
                samples[k] = samples[k].to(device, non_blocking=True)

        terms={}


        imgs, pred,mask = model(samples['img'], samples['mask'],samples['mask_image'],samples['dist_map'],mask_ratio=args.mask_ratio)


        dis_input_real = imgs

        dis_input_fake = pred.detach()

        dis_real, _ = dis_model(dis_input_real)

        dis_fake, _ = dis_model(dis_input_fake)

        dis_real_loss = adversarial_loss(dis_real, True, True)
        dis_fake_loss = adversarial_loss(dis_fake, False, True)
        dis_loss = (dis_real_loss + dis_fake_loss) / 2
        dis_loss=dis_loss*20
        terms["dis_loss"] = dis_loss


        dis_loss.backward()
        dis_optimizer.step()


        gen_l2_loss = mean_flat((imgs - pred) ** 2).mean()
        gen_l2_loss = gen_l2_loss * 5
        gen_loss = gen_l2_loss

        terms["gen_l2_loss"] = gen_l2_loss


        gen_l1_loss = l1_loss(pred * samples['mask'], imgs * samples['mask'])
        gen_l1_loss = gen_l1_loss * 20 *0.7
        gen_loss =  gen_loss+gen_l1_loss

        terms["gen_l1_loss"] = gen_l1_loss


        gen_input_fake = pred
        gen_fake, _ = dis_model(gen_input_fake)
        gen_gan_loss = adversarial_loss(gen_fake, True, False) * 8
        terms["gen_gan_loss"] = gen_gan_loss
        gen_loss = gen_loss + gen_gan_loss


        gen_content_loss = perceptual_loss(pred, imgs)
        gen_content_loss = gen_content_loss * 2
        terms["gen_perceptual_loss"] = gen_content_loss
        gen_loss = gen_loss + gen_content_loss


        gen_style_loss = style_loss(pred * samples['mask'], imgs * samples['mask'])
        gen_style_loss = style_loss(pred, imgs)

        gen_style_loss = gen_style_loss * 1000

        terms["gen_style_loss"] = gen_style_loss
        gen_loss = gen_loss + gen_style_loss


        loss_value = gen_loss.item()


        gen_l2_loss=terms["gen_l2_loss"].item()
        gen_l1_loss=terms["gen_l1_loss"].item()
        gen_gan_loss=terms["gen_gan_loss"].item()
        gen_perceptual_loss=terms["gen_perceptual_loss"].item()
        gen_style_loss=terms["gen_style_loss"].item()


        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)


        loss_scaler(gen_loss, optimizer, parameters=model.parameters(),
                    update_grad=True)


        metric_logger.update(loss=loss_value)


        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)


        gen_l2_loss_reduce = misc.all_reduce_mean(gen_l2_loss)
        gen_l1_loss_reduce = misc.all_reduce_mean(gen_l1_loss)
        gen_gan_loss_reduce = misc.all_reduce_mean(gen_gan_loss)
        gen_perceptual_loss_reduce = misc.all_reduce_mean(gen_perceptual_loss)
        gen_style_loss_reduce = misc.all_reduce_mean(gen_style_loss)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)


            log_writer.add_scalar('gen_l2_loss', gen_l2_loss_reduce, epoch_1000x)
            log_writer.add_scalar('gen_l1_loss', gen_l1_loss_reduce, epoch_1000x)
            log_writer.add_scalar('gen_gan_loss', gen_gan_loss_reduce, epoch_1000x)
            log_writer.add_scalar('gen_perceptual_loss', gen_perceptual_loss_reduce, epoch_1000x)
            log_writer.add_scalar('gen_style_loss', gen_style_loss_reduce, epoch_1000x)

            log_writer.add_scalar('lr', lr, epoch_1000x)

        if data_iter_step % 200 == 0:
            print("----first and is_process----")
            first = False

            model_without_ddp = model.module if hasattr(model, 'module') else model
            os.makedirs(args.output_dir + '/samples', exist_ok=True)


            mask = mask[:8].detach()


            mask = torch.einsum('nchw->nhwc', mask).detach()


            x = torch.einsum('nchw->nhwc', samples['img'][:8])
            input_x = torch.einsum('nchw->nhwc', samples['mask_image'][:8])


            y_pred_res=torch.einsum('nchw->nhwc', pred[:8])

            mask_data=torch.einsum('nchw->nhwc', samples["mask"][:8])

            im_masked = input_x
            im_masked = im_masked.cpu()

            im_masked = torch.cat(tuple(im_masked), dim=0)


            y_pred_res = y_pred_res
            y_pred_res = y_pred_res.cpu()

            y_pred_res = torch.cat(tuple(y_pred_res), dim=0)


            x = x.cpu()

            mask=mask.cpu()
            x = torch.cat(tuple(x), dim=0)

            mask = torch.cat(tuple(mask), dim=0)


            mask = mask.repeat(1, 1, 3)


            images = torch.cat([x.float(), im_masked.float(), mask.float()], dim=1)
            images = torch.clip((images * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255, 0, 255).int()


            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device)


            x_vis = torch.clip((x * std + mean) * 255, 0, 255).int()
            im_masked_vis = torch.clip((im_masked * std + mean) * 255, 0, 255).int()
            y_pred_vis= torch.clip((y_pred_res * std + mean) * 255, 0, 255).int()


            mask_vis = torch.clip(mask * 255, 0, 255).int()


            images = torch.cat([x_vis.float(), im_masked_vis.float(),  mask_vis.float(),y_pred_vis.float()], dim=1)

            images = images.numpy().astype(np.uint8)

            path = os.path.join(args.output_dir, 'samples')
            name = os.path.join(path, str(epoch).zfill(5)+'_'+str(data_iter_step).zfill(10) + ".jpg")


            cv2.imwrite(name, images[:, :, ::-1])


    metric_logger.synchronize_between_processes()

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
