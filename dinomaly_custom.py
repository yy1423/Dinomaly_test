"""
Dinomaly: 自作データセット汎用の学習・検証スクリプト

============================================================
対応ディレクトリ構造（以下のいずれかを自動検出）:

【パターンA: MVTec形式】
  data_path/
    train/good/          ← 正常画像
    test/good/           ← 正常テスト画像
    test/<defect_type>/  ← 異常テスト画像（フォルダ名が欠陥種別）
    ground_truth/<defect_type>/  ← マスク画像（省略可）

【パターンB: good/bad形式】
  data_path/
    train/good/          ← 正常画像
    test/good/           ← 正常テスト画像
    test/bad/            ← 異常テスト画像
    ground_truth/bad/    ← マスク画像（省略可）

【パターンC: vial形式（test_public）】
  data_path/
    train/good/                    ← 正常画像
    test_public/good/              ← 正常テスト画像
    test_public/bad/               ← 異常テスト画像
    test_public/ground_truth/bad/  ← マスク画像（省略可）

※ マスク画像は同名.png または 同名_mask.png に対応
※ 画像形式: png, jpg, jpeg, bmp, tiff, JPG

============================================================
使い方:
  python dinomaly_custom.py --data_path ./Dataset/my_product

主なオプション:
  --data_path       データセットのルートパス
  --encoder_weight  DINOv3 ViT-B/16の重みパス
  --batch_size      バッチサイズ (デフォルト: 8)
  --total_iters     学習イテレーション数 (デフォルト: 10000)
  --image_size      リサイズサイズ (デフォルト: 512)
  --crop_size       クロップサイズ (デフォルト: 448)
  --eval_interval   検証間隔 (デフォルト: 2000)
  --save_name       保存名 (デフォルト: データセットフォルダ名)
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

IMG_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.JPG')


# ============================================================
# 汎用テストデータセット
# ============================================================
class CustomTestDataset(torch.utils.data.Dataset):
    """
    複数のディレクトリ構造パターンに自動対応するテストデータセット。
    マスクがない場合は画像レベル評価のみ（ピクセルレベルはゼロマスクで代替）。
    """

    def __init__(self, root, transform, gt_transform):
        self.transform = transform
        self.gt_transform = gt_transform
        self.img_paths = []
        self.gt_paths = []
        self.labels = []

        # ディレクトリ構造を自動検出
        test_dir, gt_dir = self._detect_structure(root)
        if test_dir is None:
            raise FileNotFoundError(
                f'テストデータが見つかりません。対応構造を確認してください: {root}')

        # good フォルダ（正常画像）
        good_dir = os.path.join(test_dir, 'good')
        if os.path.isdir(good_dir):
            for p in sorted(self._glob_images(good_dir)):
                self.img_paths.append(p)
                self.gt_paths.append(None)
                self.labels.append(0)

        # 異常フォルダ（good以外のサブフォルダ、ground_truth除外）
        if os.path.isdir(test_dir):
            defect_dirs = [
                d for d in sorted(os.listdir(test_dir))
                if os.path.isdir(os.path.join(test_dir, d))
                and d not in ('good', 'ground_truth')
            ]
            for defect_type in defect_dirs:
                defect_dir = os.path.join(test_dir, defect_type)
                # gt_dirの下に同名フォルダがあるか
                defect_gt_dir = None
                if gt_dir is not None:
                    candidate = os.path.join(gt_dir, defect_type)
                    if os.path.isdir(candidate):
                        defect_gt_dir = candidate
                    # ground_truth直下にマスクがある場合（フォルダなし）
                    elif gt_dir is not None and defect_type == 'bad':
                        defect_gt_dir = gt_dir

                for p in sorted(self._glob_images(defect_dir)):
                    mask = self._find_mask(p, defect_gt_dir)
                    self.img_paths.append(p)
                    self.gt_paths.append(mask)
                    self.labels.append(1)

        n_good = sum(1 for l in self.labels if l == 0)
        n_bad = sum(1 for l in self.labels if l == 1)
        n_mask = sum(1 for g in self.gt_paths if g is not None)
        print(f'[CustomTestDataset] good={n_good}, bad={n_bad}, マスクあり={n_mask}')

    def _detect_structure(self, root):
        """ディレクトリ構造を自動検出して (test_dir, gt_dir) を返す"""
        # パターンC: test_public/
        tp = os.path.join(root, 'test_public')
        if os.path.isdir(tp):
            gt = os.path.join(tp, 'ground_truth')
            return tp, gt if os.path.isdir(gt) else None

        # パターンA/B: test/
        td = os.path.join(root, 'test')
        if os.path.isdir(td):
            gt = os.path.join(root, 'ground_truth')
            return td, gt if os.path.isdir(gt) else None

        return None, None

    def _glob_images(self, directory):
        """指定ディレクトリ内の画像ファイルを全取得"""
        files = []
        for ext in IMG_EXTENSIONS:
            files.extend(glob.glob(os.path.join(directory, ext)))
        return files

    def _find_mask(self, img_path, gt_dir):
        """画像パスに対応するマスクファイルを探す"""
        if gt_dir is None or not os.path.isdir(gt_dir):
            return None
        fname = os.path.splitext(os.path.basename(img_path))[0]
        # 候補: 同名_mask.png, 同名.png
        for suffix in (f'{fname}_mask.png', f'{fname}.png'):
            candidate = os.path.join(gt_dir, suffix)
            if os.path.exists(candidate):
                return candidate
        return None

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
    setup_seed(args.seed)

    data_transform, gt_transform = get_data_transforms(args.image_size, args.crop_size)

    # --- 学習データ: train/good ---
    train_path = os.path.join(args.data_path, 'train')
    if not os.path.isdir(train_path):
        raise FileNotFoundError(f'学習データが見つかりません: {train_path}')
    train_data = ImageFolder(root=train_path, transform=data_transform)
    train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, drop_last=True)

    # --- テストデータ ---
    test_data = CustomTestDataset(root=args.data_path, transform=data_transform,
                                  gt_transform=gt_transform)
    test_dataloader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)

    print_fn(f'学習画像数: {len(train_data)}')
    print_fn(f'テスト画像数: {len(test_data)}')
    print_fn(f'設定: batch_size={args.batch_size}, iters={args.total_iters}, '
             f'image={args.image_size}→{args.crop_size}')

    # --- モデル構築 ---
    from dinov3.hub.backbones import load_dinov3_model

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder = load_dinov3_model('dinov3_vitb16',
                                layers_to_extract_from=target_layers,
                                pretrained_weight_path=args.encoder_weight)
    embed_dim, num_heads = 768, 12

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

    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4,
                            amsgrad=False, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=args.lr, final_value=args.lr / 10,
                                       total_iters=args.total_iters, warmup_iters=100)

    # --- 学習ループ ---
    import copy

    save_path = os.path.join(args.save_dir, args.save_name)
    os.makedirs(save_path, exist_ok=True)

    best_i_auroc = 0.0
    best_iter = 0
    best_bottleneck_state = None
    best_decoder_state = None

    it = 0
    for epoch in range(int(np.ceil(args.total_iters / len(train_dataloader)))):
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
                print_fn(f'\n--- 評価 (iter {it+1}/{args.total_iters}) ---')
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
            if it == args.total_iters:
                break

        print_fn(f'iter [{it}/{args.total_iters}], loss: {np.mean(loss_list):.4f}')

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

    parser = argparse.ArgumentParser(
        description='Dinomaly - 自作データセット汎用 学習・検証',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # データ
    parser.add_argument('--data_path', type=str, required=True,
                        help='データセットのルートパス')
    parser.add_argument('--encoder_weight', type=str,
                        default='./dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
                        help='DINOv3 ViT-B/16 事前学習重みパス')

    # 学習パラメータ
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--total_iters', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--eval_interval', type=int, default=500,
                        help='何イテレーションごとに検証するか')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)

    # 保存
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default=None,
                        help='保存名（未指定時はデータセットフォルダ名）')

    args = parser.parse_args()

    if args.save_name is None:
        args.save_name = f'dinomaly_{os.path.basename(os.path.normpath(args.data_path))}'

    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(f'Device: {device}')

    train_and_eval(args)
