"""
Dinomaly: カメラ入力によるリアルタイム異常検知推論スクリプト

MvImport/camera_grab_image.py の cs_camera クラスを使い、
学習済みモデルでカメラ映像に対してリアルタイムに推論を行う。

============================================================
使い方:
  python dinomaly_realtime.py \
    --model_path ./saved_results/dinomaly_vial/model.pth

主なオプション:
  --model_path       学習済みモデルパス (model.pth)
  --encoder_weight   DINOv3 ViT-B/16の重みパス
  --threshold        異常判定の閾値 (未指定時はスコアのみ表示)
  --image_size       リサイズサイズ (デフォルト: 512)
  --crop_size        クロップサイズ (デフォルト: 448)
  --exposure_time    カメラ露光時間[us] (デフォルト: 4000)
  --fps              カメラFPS (デフォルト: 15.0)

操作:
  q / ESC : 終了
  s       : 現在のフレームとヒートマップを保存
"""

import torch
import torch.nn as nn
from dataset import get_data_transforms
import numpy as np
import os
import sys
import time
import threading
import queue
from PIL import Image
from torch.nn import functional as F
from functools import partial
import cv2
import warnings
import argparse

from models.uad import ViTill
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import cal_anomaly_maps, get_gaussian_kernel, min_max_norm, cvt2heatmap, show_cam_on_image
from MvImport.camera_grab_image import cs_camera

warnings.filterwarnings("ignore")

# ImageNetの正規化パラメータ
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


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


def preprocess_frame(frame, transform):
    """カメラフレーム(BGR numpy)をモデル入力テンソルに変換"""
    # BGR -> RGB -> PIL
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = transform(pil_img)
    return tensor.unsqueeze(0)  # バッチ次元追加


def run_realtime(args):
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    # データ変換（推論用）
    data_transform, _ = get_data_transforms(args.image_size, args.crop_size)

    # モデル構築 & 重み読み込み
    print('モデル読み込み中...')
    model, bottleneck, decoder = build_model(args.encoder_weight, device)
    model = load_trained_weights(model, bottleneck, decoder, args.model_path, device)
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
    print('モデル準備完了')

    # カメラ初期化
    print('カメラ初期化中...')
    camera = cs_camera()

    # カメラスレッド用
    stop_event = threading.Event()
    frame_queue = queue.Queue(maxsize=2)
    setting_data = {"ad_inference": True}

    # カメラスレッド開始
    cam_thread = threading.Thread(
        target=camera.camera_thread,
        args=(stop_event, frame_queue, args.exposure_time, args.fps, setting_data),
        daemon=True
    )
    cam_thread.start()
    print('カメラ開始。q/ESCで終了、sで画像保存')

    save_count = 0
    save_dir = './realtime_results'

    try:
        with torch.no_grad():
            while True:
                # キューからフレーム取得
                try:
                    packet = frame_queue.get(timeout=2.0)
                except queue.Empty:
                    continue

                if packet is None:
                    break

                frame = packet["raw"]  # BGR numpy配列

                # 推論
                t_start = time.time()
                input_tensor = preprocess_frame(frame, data_transform).to(device)
                en, de = model(input_tensor)
                anomaly_map, _ = cal_anomaly_maps(en, de, input_tensor.shape[-1])
                anomaly_map = gaussian_kernel(anomaly_map)
                t_infer = time.time() - t_start

                # 異常スコア計算（上位1%の平均）
                amap = anomaly_map[0, 0].cpu().numpy()
                flat = amap.ravel()
                top_k = max(1, int(len(flat) * 0.01))
                score = float(np.sort(flat)[-top_k:].mean())

                # 判定
                if args.threshold is not None:
                    label = 'NG' if score >= args.threshold else 'OK'
                    label_color = (0, 0, 255) if label == 'NG' else (0, 255, 0)
                else:
                    label = '-'
                    label_color = (255, 255, 255)

                # ヒートマップ生成
                heatmap_norm = min_max_norm(amap)
                heatmap_colored = cvt2heatmap(heatmap_norm * 255)

                # 入力画像の逆正規化（表示用）
                img_np = input_tensor[0].permute(1, 2, 0).cpu().numpy()
                img_np = (img_np * STD + MEAN)
                img_np = np.clip(img_np * 255, 0, 255).astype('uint8')
                img_bgr = img_np[:, :, ::-1].copy()

                # ヒートマップ重畳
                overlay = show_cam_on_image(img_bgr, heatmap_colored)

                # 表示サイズに合わせる
                display_h = 480
                # 元フレーム表示
                frame_display = cv2.resize(frame, (int(display_h * frame.shape[1] / frame.shape[0]), display_h))
                # ヒートマップ表示
                overlay_display = cv2.resize(overlay, (display_h, display_h))
                # ヒートマップのみ表示
                heatmap_display = cv2.resize(heatmap_colored, (display_h, display_h))

                # スコアとFPS表示
                fps_text = f'Infer: {1.0/t_infer:.1f} FPS ({t_infer*1000:.0f}ms)'
                score_text = f'Score: {score:.4f}'

                cv2.putText(overlay_display, fps_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(overlay_display, score_text, (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if args.threshold is not None:
                    cv2.putText(overlay_display, f'{label} (thr={args.threshold:.4f})', (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, label_color, 2)

                # 並べて表示
                combined = np.hstack([frame_display, overlay_display, heatmap_display])
                cv2.imshow('Dinomaly Realtime - Raw | Overlay | Heatmap', combined)

                # キー入力
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    break
                elif key == ord('s'):
                    os.makedirs(save_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(save_dir, f'frame_{save_count:04d}.png'), frame)
                    cv2.imwrite(os.path.join(save_dir, f'overlay_{save_count:04d}.png'), overlay)
                    cv2.imwrite(os.path.join(save_dir, f'heatmap_{save_count:04d}.png'), heatmap_colored)
                    print(f'保存完了: frame_{save_count:04d} (score={score:.4f})')
                    save_count += 1

                # キューに溜まった古いフレームを捨てる
                while not frame_queue.empty():
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        break

    except KeyboardInterrupt:
        print('\n中断されました')
    finally:
        # クリーンアップ
        print('終了処理中...')
        stop_event.set()
        cam_thread.join(timeout=5)
        camera.stop_camera_thread()
        camera.destroy_handle()
        cv2.destroyAllWindows()
        print('終了')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Dinomaly - カメラ入力リアルタイム推論',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--model_path', type=str, required=True,
                        help='学習済みモデルパス (model.pth)')
    parser.add_argument('--encoder_weight', type=str,
                        default='./dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
                        help='DINOv3 ViT-B/16 事前学習重みパス')
    parser.add_argument('--threshold', type=float, default=None,
                        help='異常判定の閾値（未指定時はスコアのみ表示）')
    parser.add_argument('--image_size', type=int, default=512,
                        help='リサイズサイズ')
    parser.add_argument('--crop_size', type=int, default=448,
                        help='クロップサイズ')
    parser.add_argument('--exposure_time', type=float, default=4000,
                        help='カメラ露光時間[us]')
    parser.add_argument('--fps', type=float, default=15.0,
                        help='カメラFPS')

    args = parser.parse_args()
    run_realtime(args)
