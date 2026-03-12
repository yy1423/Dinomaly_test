"""
Dinomaly: 学習済みモデルによる推論スクリプト

指定ディレクトリ内の画像に対して異常スコアとヒートマップを出力する。

============================================================
使い方:
  python dinomaly_inference.py \
    --image_dir ./path/to/images \
    --model_path ./saved_results/dinomaly_vial/model.pth

出力（--output_dir に保存）:
  results.csv          ← 画像パス, 異常スコア, 判定
  heatmaps/            ← ヒートマップ重畳画像
  anomaly_maps/        ← 生の異常マップ (npy)

主なオプション:
  --image_dir      推論対象の画像ディレクトリ
  --model_path     学習済みモデルパス (model.pth)
  --encoder_weight DINOv3 ViT-B/16の重みパス
  --output_dir     出力先ディレクトリ (デフォルト: ./inference_results)
  --threshold      異常判定の閾値 (未指定時は閾値なし、スコアのみ出力)
  --image_size     リサイズサイズ (デフォルト: 512)
  --crop_size      クロップサイズ (デフォルト: 448)
  --batch_size     バッチサイズ (デフォルト: 8)
  --save_heatmap   ヒートマップ画像を保存する (デフォルト: True)
  --save_npy       異常マップのnpy保存 (デフォルト: False)
"""

import torch
import torch.nn as nn
from dataset import get_data_transforms
import numpy as np
import os
import glob
import csv
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torch.nn import functional as F
from functools import partial
import cv2
import warnings

from models.uad import ViTill
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import cal_anomaly_maps, get_gaussian_kernel, min_max_norm, cvt2heatmap, show_cam_on_image

warnings.filterwarnings("ignore")

IMG_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.JPG')

# ImageNetの正規化パラメータ（逆変換用）
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class ImageDirDataset(Dataset):
    """指定ディレクトリ内の画像を読み込むシンプルなデータセット"""

    def __init__(self, image_dir, transform):
        self.transform = transform
        self.img_paths = []
        for ext in IMG_EXTENSIONS:
            self.img_paths.extend(glob.glob(os.path.join(image_dir, ext)))
        self.img_paths = sorted(self.img_paths)

        if len(self.img_paths) == 0:
            # サブディレクトリも探索
            for ext in IMG_EXTENSIONS:
                self.img_paths.extend(glob.glob(os.path.join(image_dir, '**', ext), recursive=True))
            self.img_paths = sorted(self.img_paths)

        print(f'[ImageDirDataset] 画像数: {len(self.img_paths)}')

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        img_t = self.transform(img)
        return img_t, self.img_paths[idx]


def build_model(encoder_weight, device):
    """モデル構築（エンコーダ + ボトルネック + デコーダ）"""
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

    return model, bottleneck, decoder


def load_trained_weights(model, bottleneck, decoder, model_path, device):
    """学習済み重みの読み込み"""
    checkpoint = torch.load(model_path, map_location=device)
    bottleneck.load_state_dict(checkpoint['bottleneck'])
    decoder.load_state_dict(checkpoint['decoder'])
    model = model.to(device)
    model.eval()
    print(f'学習済みモデル読み込み: {model_path}')
    return model


def inference(args):
    data_transform, _ = get_data_transforms(args.image_size, args.crop_size)

    dataset = ImageDirDataset(args.image_dir, data_transform)
    if len(dataset) == 0:
        print(f'エラー: 画像が見つかりません: {args.image_dir}')
        return

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # モデル構築 & 重み読み込み
    model, bottleneck, decoder = build_model(args.encoder_weight, device)
    model = load_trained_weights(model, bottleneck, decoder, args.model_path, device)

    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)

    # 出力ディレクトリ作成
    os.makedirs(args.output_dir, exist_ok=True)
    if args.save_heatmap:
        heatmap_dir = os.path.join(args.output_dir, 'heatmaps')
        os.makedirs(heatmap_dir, exist_ok=True)
    if args.save_npy:
        npy_dir = os.path.join(args.output_dir, 'anomaly_maps')
        os.makedirs(npy_dir, exist_ok=True)

    # 推論
    import time

    results = []
    dir_counters = {}  # ディレクトリごとの通し番号カウンター
    with torch.no_grad():
        for imgs, paths in dataloader:
            imgs = imgs.to(device)

            # バッチ単位の推論時間計測
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            t_start = time.time()

            en, de = model(imgs)
            anomaly_map, _ = cal_anomaly_maps(en, de, imgs.shape[-1])
            anomaly_map = gaussian_kernel(anomaly_map)

            if device.startswith('cuda'):
                torch.cuda.synchronize()
            t_end = time.time()

            batch_time = t_end - t_start
            per_image_time = batch_time / imgs.shape[0]

            for i in range(imgs.shape[0]):
                amap = anomaly_map[i, 0].cpu().numpy()
                img_path = paths[i]

                # ディレクトリ名と通し番号で保存名を生成
                dir_name = os.path.basename(os.path.dirname(img_path))
                if dir_name not in dir_counters:
                    dir_counters[dir_name] = 0
                dir_counters[dir_name] += 1
                save_name = f'{dir_name}_{dir_counters[dir_name]:04d}'

                # 異常スコア（上位1%の平均）
                flat = amap.ravel()
                top_k = max(1, int(len(flat) * 0.01))
                score = float(np.sort(flat)[-top_k:].mean())

                # 判定
                if args.threshold is not None:
                    label = 'NG' if score >= args.threshold else 'OK'
                else:
                    label = '-'

                results.append({
                    'path': img_path,
                    'filename': f'{save_name}.png',
                    'score': score,
                    'label': label,
                    'time_ms': per_image_time * 1000,
                })

                # ヒートマップ保存
                if args.save_heatmap:
                    img_np = imgs[i].permute(1, 2, 0).cpu().numpy()
                    img_np = (img_np * STD + MEAN)
                    img_np = np.clip(img_np * 255, 0, 255).astype('uint8')
                    img_bgr = img_np[:, :, ::-1]

                    heatmap = cvt2heatmap(min_max_norm(amap) * 255)
                    overlay = show_cam_on_image(img_bgr, heatmap)

                    # スコアと推論時間をテキストとして描画
                    text_score = f'Score: {score:.4f}'
                    text_time = f'Time: {per_image_time*1000:.1f}ms'
                    cv2.putText(overlay, text_score, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(overlay, text_time, (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                    save_path = os.path.join(heatmap_dir, f'{save_name}_heatmap.png')
                    cv2.imwrite(save_path, overlay)

                # npy保存
                if args.save_npy:
                    save_path = os.path.join(npy_dir, f'{save_name}.npy')
                    np.save(save_path, amap)

    # CSV出力
    csv_path = os.path.join(args.output_dir, 'results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'score', 'label', 'time_ms', 'path'])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    # コンソール出力
    print(f'\n{"="*60}')
    print(f'推論結果: {len(results)} 枚')
    print(f'{"="*60}')
    print(f'{"ファイル名":<40} {"スコア":>8} {"判定":>4} {"時間(ms)":>8}')
    print(f'{"-"*68}')
    for r in results:
        print(f'{r["filename"]:<40} {r["score"]:>8.4f} {r["label"]:>4} {r["time_ms"]:>8.1f}')

    scores = [r['score'] for r in results]
    times = [r['time_ms'] for r in results]
    print(f'{"-"*68}')
    print(f'スコア: min={min(scores):.4f}, max={max(scores):.4f}, mean={np.mean(scores):.4f}')
    print(f'推論時間: mean={np.mean(times):.1f}ms/枚')

    if args.threshold is not None:
        n_ng = sum(1 for r in results if r['label'] == 'NG')
        print(f'閾値: {args.threshold:.4f} → OK={len(results)-n_ng}, NG={n_ng}')

    print(f'\n出力先: {args.output_dir}')
    print(f'  CSV: {csv_path}')
    if args.save_heatmap:
        print(f'  ヒートマップ: {heatmap_dir}/')
    if args.save_npy:
        print(f'  異常マップ(npy): {npy_dir}/')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Dinomaly - 学習済みモデルによる推論',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--image_dir', type=str, required=True,
                        help='推論対象の画像ディレクトリ')
    parser.add_argument('--model_path', type=str, required=True,
                        help='学習済みモデルパス (model.pth)')
    parser.add_argument('--encoder_weight', type=str,
                        default='./dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
                        help='DINOv3 ViT-B/16 事前学習重みパス')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='出力先ディレクトリ')
    parser.add_argument('--threshold', type=float, default=None,
                        help='異常判定の閾値（未指定時はスコアのみ）')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_heatmap', action='store_true', default=True,
                        help='ヒートマップ画像を保存 (デフォルト: True)')
    parser.add_argument('--no_heatmap', action='store_true',
                        help='ヒートマップ保存を無効化')
    parser.add_argument('--save_npy', action='store_true', default=False,
                        help='異常マップをnpyで保存')

    args = parser.parse_args()
    if args.no_heatmap:
        args.save_heatmap = False

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    inference(args)
