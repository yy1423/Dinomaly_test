"""
Dinomaly: vialカテゴリ専用の学習・推論スクリプト
使い方:
  python dinomaly_vial.py --data_path ./Dataset/vial
"""

import torch
import torch.nn as nn
from dataset import get_data_transforms
from torchvision.datasets import ImageFolder
import numpy as np
import random
import os
from torch.utils.data import DataLoader

from models.uad import ViTill
from dinov1.utils import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import evaluation_batch, global_cosine_hm_percent, WarmCosineScheduler
from functools import partial
from optimizers import StableAdamW
import warnings
import logging
from PIL import Image
import glob
from torch.nn import functional as F

warnings.filterwarnings("ignore")


# ============================================================
# vial用データセット（test_public構造に対応）
# ============================================================
class VialTestDataset(torch.utils.data.Dataset):
    """
    test_public/good, test_public/bad, test_public/ground_truth/bad に対応
    """
    def __init__(self, root, transform, gt_transform):
        self.transform = transform
        self.gt_transform = gt_transform

        good_dir = os.path.join(root, 'test_public', 'good')
        bad_dir = os.path.join(root, 'test_public', 'bad')
        gt_dir = os.path.join(root, 'test_public', 'ground_truth', 'bad')

        self.img_paths = []
        self.gt_paths = []
        self.labels = []

        # 正常画像
        for p in sorted(glob.glob(os.path.join(good_dir, '*.png'))):
            self.img_paths.append(p)
            self.gt_paths.append(None)
            self.labels.append(0)

        # 異常画像 + マスク
        for p in sorted(glob.glob(os.path.join(bad_dir, '*.png'))):
            fname = os.path.splitext(os.path.basename(p))[0]
            mask_path = os.path.join(gt_dir, fname + '_mask.png')
            if not os.path.exists(mask_path):
                # _mask サフィックスなしも試す
                mask_path = os.path.join(gt_dir, fname + '.png')
            self.img_paths.append(p)
            self.gt_paths.append(mask_path if os.path.exists(mask_path) else None)
            self.labels.append(1)

        print(f'VialTestDataset: good={sum(1 for l in self.labels if l==0)}, '
              f'bad={sum(1 for l in self.labels if l==1)}')

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        img = self.transform(img)

        if self.labels[idx] == 0 or self.gt_paths[idx] is None:
            gt = torch.zeros([1, img.size()[-2], img.size()[-1]])
        else:
            gt = Image.open(self.gt_paths[idx])
            gt = self.gt_transform(gt)

        return img, gt, self.labels[idx], self.img_paths[idx]


# ============================================================
# ユーティリティ
# ============================================================
def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))
    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)
    return logger


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 学習 & 検証
# ============================================================
def train_and_eval(args):
    setup_seed(1)

    total_iters = 5000
    batch_size = 8
    image_size = 512
    crop_size = 448

    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    # --- 学習データ: train/good ---
    train_path = os.path.join(args.data_path, 'train')
    train_data = ImageFolder(root=train_path, transform=data_transform)
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                                  num_workers=4, drop_last=True)

    # --- テストデータ: test_public (good + bad + ground_truth) ---
    test_data = VialTestDataset(root=args.data_path, transform=data_transform,
                                gt_transform=gt_transform)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                                 num_workers=4)

    print_fn(f'学習画像数: {len(train_data)}')
    print_fn(f'テスト画像数: {len(test_data)}')

    # --- モデル構築 ---
    from dinov3.hub.backbones import load_dinov3_model

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder_name = 'dinov3_vitb16'
    encoder_weight = args.encoder_weight

    encoder = load_dinov3_model(encoder_name, layers_to_extract_from=target_layers,
                                pretrained_weight_path=encoder_weight)

    embed_dim, num_heads = 768, 12  # ViT-B

    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])

    decoder = nn.ModuleList()
    for _ in range(8):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                       attn=LinearAttention2)
        decoder.append(blk)

    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder,
                   target_layers=target_layers, mask_neighbor_size=0,
                   fuse_layer_encoder=fuse_layer_encoder,
                   fuse_layer_decoder=fuse_layer_decoder)
    model = model.to(device)

    trainable = nn.ModuleList([bottleneck, decoder])

    # 重み初期化
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4,
                            amsgrad=False, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4,
                                       total_iters=total_iters, warmup_iters=100)

    # --- 学習ループ ---
    import copy

    save_path = os.path.join(args.save_dir, args.save_name)
    os.makedirs(save_path, exist_ok=True)

    best_i_auroc = 0.0
    best_iter = 0
    best_bottleneck_state = None
    best_decoder_state = None

    it = 0
    for epoch in range(int(np.ceil(total_iters / len(train_dataloader)))):
        model.train()
        model.encoder.eval()

        loss_list = []
        for img, label in train_dataloader:
            img = img.to(device)
            en, de = model(img)

            p_final = 0.9
            p = min(p_final * it / 1000, p_final)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            lr_scheduler.step()

            # 定期評価
            if (it + 1) % args.eval_interval == 0:
                print_fn(f'\n--- 評価 (iter {it+1}/{total_iters}) ---')
                results = evaluation_batch(model, test_dataloader, device,
                                           max_ratio=0.01, resize_mask=256)
                auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
                print_fn(f'  I-AUROC: {auroc_sp:.4f}, I-AP: {ap_sp:.4f}, I-F1: {f1_sp:.4f}')
                print_fn(f'  P-AUROC: {auroc_px:.4f}, P-AP: {ap_px:.4f}, P-F1: {f1_px:.4f}, P-AUPRO: {aupro_px:.4f}')

                # ベストモデル更新
                if auroc_sp > best_i_auroc:
                    best_i_auroc = auroc_sp
                    best_iter = it + 1
                    best_bottleneck_state = copy.deepcopy(bottleneck.state_dict())
                    best_decoder_state = copy.deepcopy(decoder.state_dict())
                    torch.save({
                        'bottleneck': best_bottleneck_state,
                        'decoder': best_decoder_state,
                        'iter': best_iter,
                        'i_auroc': auroc_sp,
                        'p_auroc': auroc_px,
                    }, os.path.join(save_path, 'model_best.pth'))
                    print_fn(f'  ★ ベスト更新 (I-AUROC: {auroc_sp:.4f} @ iter {best_iter})')
                else:
                    print_fn(f'  （ベスト: I-AUROC {best_i_auroc:.4f} @ iter {best_iter}）')

                model.train()
                model.encoder.eval()

            it += 1
            if it == total_iters:
                break

        print_fn(f'iter [{it}/{total_iters}], loss: {np.mean(loss_list):.4f}')

    # --- 最終モデル保存 ---
    torch.save({
        'bottleneck': bottleneck.state_dict(),
        'decoder': decoder.state_dict(),
        'iter': it,
    }, os.path.join(save_path, 'model_last.pth'))

    # --- 最終評価（ベストモデルで） ---
    if best_bottleneck_state is not None:
        bottleneck.load_state_dict(best_bottleneck_state)
        decoder.load_state_dict(best_decoder_state)
        print_fn(f'\n========== 最終評価 (ベストモデル @ iter {best_iter}) ==========')
    else:
        print_fn('\n========== 最終評価 ==========')

    results = evaluation_batch(model, test_dataloader, device,
                               max_ratio=0.01, resize_mask=256)
    auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
    print_fn(f'  I-AUROC: {auroc_sp:.4f}, I-AP: {ap_sp:.4f}, I-F1: {f1_sp:.4f}')
    print_fn(f'  P-AUROC: {auroc_px:.4f}, P-AP: {ap_px:.4f}, P-F1: {f1_px:.4f}, P-AUPRO: {aupro_px:.4f}')

    print_fn(f'\nモデル保存先: {save_path}/')
    print_fn(f'  model_best.pth  ← ベスト (iter {best_iter}, I-AUROC {best_i_auroc:.4f})')
    print_fn(f'  model_last.pth  ← 最終 (iter {it})')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Dinomaly - vial単品学習・推論')
    parser.add_argument('--data_path', type=str, default='./Dataset/vial')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default='dinomaly_vial')
    parser.add_argument('--encoder_weight', type=str,
                        default='weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
    parser.add_argument('--eval_interval', type=int, default=500,
                        help='何イテレーションごとに検証するか')
    args = parser.parse_args()

    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(f'Device: {device}')

    train_and_eval(args)
