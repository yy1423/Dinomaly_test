"""
ベストモデルでtest_public画像に対して推論し、評価指標とヒートマップを出力する。
"""

import torch
import torch.nn as nn
from dataset import get_data_transforms
import numpy as np
import os
import glob
from torch.utils.data import DataLoader
from PIL import Image
from torch.nn import functional as F
from functools import partial
import cv2
import warnings

from models.uad import ViTill
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import cal_anomaly_maps, get_gaussian_kernel, min_max_norm, cvt2heatmap, show_cam_on_image, evaluation_batch

warnings.filterwarnings("ignore")

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class VialTestDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform, gt_transform):
        self.transform = transform
        self.gt_transform = gt_transform

        good_dir = os.path.join(root, 'test_public', 'good')
        bad_dir = os.path.join(root, 'test_public', 'bad')
        gt_dir = os.path.join(root, 'test_public', 'ground_truth', 'bad')

        self.img_paths = []
        self.gt_paths = []
        self.labels = []

        for p in sorted(glob.glob(os.path.join(good_dir, '*.png'))):
            self.img_paths.append(p)
            self.gt_paths.append(None)
            self.labels.append(0)

        for p in sorted(glob.glob(os.path.join(bad_dir, '*.png'))):
            fname = os.path.splitext(os.path.basename(p))[0]
            mask_path = os.path.join(gt_dir, fname + '_mask.png')
            if not os.path.exists(mask_path):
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


def main():
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    data_path = './Dataset/vial'
    model_path = './saved_results/dinomaly_vial/model_best.pth'
    encoder_weight = './dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
    output_dir = './inference_results/vial_test_public'

    image_size = 512
    crop_size = 448
    batch_size = 8

    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    # テストデータ
    test_data = VialTestDataset(root=data_path, transform=data_transform,
                                gt_transform=gt_transform)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                                 num_workers=4)

    # モデル構築
    from dinov3.hub.backbones import load_dinov3_model

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder = load_dinov3_model('dinov3_vitb16',
                                layers_to_extract_from=target_layers,
                                pretrained_weight_path=encoder_weight)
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

    # 重み読み込み
    checkpoint = torch.load(model_path, map_location=device)
    bottleneck.load_state_dict(checkpoint['bottleneck'])
    decoder.load_state_dict(checkpoint['decoder'])
    model = model.to(device)
    model.eval()
    print(f'モデル読み込み: {model_path}')
    print(f'  iter: {checkpoint.get("iter", "?")}, I-AUROC: {checkpoint.get("i_auroc", "?")}, P-AUROC: {checkpoint.get("p_auroc", "?")}')

    # ========== 評価指標 ==========
    print('\n========== 評価指標 ==========')
    results = evaluation_batch(model, test_dataloader, device,
                               max_ratio=0.01, resize_mask=256)
    auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
    print(f'  I-AUROC: {auroc_sp:.4f}, I-AP: {ap_sp:.4f}, I-F1: {f1_sp:.4f}')
    print(f'  P-AUROC: {auroc_px:.4f}, P-AP: {ap_px:.4f}, P-F1: {f1_px:.4f}, P-AUPRO: {aupro_px:.4f}')

    # ========== ヒートマップ保存 ==========
    print('\n========== ヒートマップ保存 ==========')
    os.makedirs(os.path.join(output_dir, 'heatmaps'), exist_ok=True)
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)

    scores = []
    with torch.no_grad():
        for imgs, gts, labels, paths in test_dataloader:
            imgs = imgs.to(device)
            en, de = model(imgs)
            anomaly_map, _ = cal_anomaly_maps(en, de, imgs.shape[-1])
            anomaly_map = gaussian_kernel(anomaly_map)

            for i in range(imgs.shape[0]):
                amap = anomaly_map[i, 0].cpu().numpy()
                img_path = paths[i]
                fname = os.path.splitext(os.path.basename(img_path))[0]
                label = 'good' if labels[i] == 0 else 'bad'

                # スコア
                flat = amap.ravel()
                top_k = max(1, int(len(flat) * 0.01))
                score = float(np.sort(flat)[-top_k:].mean())
                scores.append({'fname': fname, 'label': label, 'score': score})

                # 元画像復元
                img_np = imgs[i].permute(1, 2, 0).cpu().numpy()
                img_np = (img_np * STD + MEAN)
                img_np = np.clip(img_np * 255, 0, 255).astype('uint8')
                img_bgr = img_np[:, :, ::-1].copy()

                # ヒートマップ
                heatmap = cvt2heatmap(min_max_norm(amap) * 255)
                overlay = show_cam_on_image(img_bgr, heatmap)

                # GT マスク
                gt_np = gts[i, 0].numpy()
                gt_vis = (gt_np * 255).astype('uint8')

                # 横並びで保存: 元画像 | ヒートマップ重畳 | GTマスク
                gt_bgr = cv2.cvtColor(gt_vis, cv2.COLOR_GRAY2BGR)
                combined = np.hstack([img_bgr, overlay, gt_bgr])

                save_path = os.path.join(output_dir, 'heatmaps', f'{label}_{fname}.png')
                cv2.imwrite(save_path, combined)

    # スコア一覧
    print(f'\n{"ファイル名":<30} {"ラベル":>6} {"スコア":>10}')
    print('-' * 50)
    for s in scores:
        print(f'{s["fname"]:<30} {s["label"]:>6} {s["score"]:>10.4f}')

    good_scores = [s['score'] for s in scores if s['label'] == 'good']
    bad_scores = [s['score'] for s in scores if s['label'] == 'bad']
    print(f'\ngood: min={min(good_scores):.4f}, max={max(good_scores):.4f}, mean={np.mean(good_scores):.4f}')
    print(f'bad:  min={min(bad_scores):.4f}, max={max(bad_scores):.4f}, mean={np.mean(bad_scores):.4f}')
    print(f'\n出力先: {output_dir}/heatmaps/')


if __name__ == '__main__':
    main()
