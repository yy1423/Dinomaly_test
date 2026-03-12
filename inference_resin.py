"""
Dataset/resin のデータに対して学習済みモデルで推論するスクリプト

train_resin.py で学習したモデルを使い、各フォルダの画像に対して
異常スコアとヒートマップを出力する。

使い方:
  python inference_resin.py
  python inference_resin.py --threshold 0.5
  python inference_resin.py --image_dirs 異物NG1 傷NG1
  python inference_resin.py --model_path ./saved_results/dinomaly_resin/model_best.pth
"""

import os
import sys
import subprocess
import argparse


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESIN_DIR = os.path.join(SCRIPT_DIR, 'Dataset', 'resin')

# デフォルトのモデルパス
DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, 'saved_results', 'dinomaly_resin_手持ちVerOK', 'model_best.pth')
DEFAULT_ENCODER_WEIGHT = os.path.join(SCRIPT_DIR, 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')

# 推論対象フォルダ（デフォルト: 全NGフォルダ + OK）
ALL_DIRS = ['OK', '手持ちVerOK', '異物NG1', '異物NG2', '傷NG1', '傷NG2', '手持ち傷NG']
DEFAULT_DIRS = ['異物NG1', '異物NG2', '傷NG1', '傷NG2', '手持ち傷NG']


def main():
    parser = argparse.ArgumentParser(
        description='Dataset/resin に対する Dinomaly 推論',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image_dirs', type=str, nargs='+', default=None,
                        help=f'推論対象フォルダ名 (デフォルト: NGフォルダのみ). 選択肢: {ALL_DIRS}')
    parser.add_argument('--all', action='store_true',
                        help='OK含む全フォルダを推論対象にする')
    parser.add_argument('--model_path', type=str, default=DEFAULT_MODEL_PATH,
                        help='学習済みモデルパス')
    parser.add_argument('--encoder_weight', type=str, default=DEFAULT_ENCODER_WEIGHT,
                        help='DINOv3 ViT-B/16 事前学習重みパス')
    parser.add_argument('--output_dir', type=str, default=os.path.join(SCRIPT_DIR, 'inference_results', 'resin_手持ちVerOK'),
                        help='出力先ディレクトリ')
    parser.add_argument('--threshold', type=float, default=None,
                        help='異常判定の閾値（未指定時はスコアのみ）')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--save_npy', action='store_true', default=False,
                        help='異常マップをnpyで保存')
    parser.add_argument('--no_heatmap', action='store_true',
                        help='ヒートマップ保存を無効化')
    args = parser.parse_args()

    # 推論対象フォルダの決定
    if args.all:
        target_dirs = ALL_DIRS
    elif args.image_dirs is not None:
        target_dirs = args.image_dirs
    else:
        target_dirs = DEFAULT_DIRS

    print('=== Dataset/resin 推論スクリプト ===\n')
    print(f'モデル: {args.model_path}')
    print(f'対象フォルダ: {target_dirs}')
    if args.threshold is not None:
        print(f'閾値: {args.threshold}')
    print()

    # モデルファイルの存在確認
    if not os.path.isfile(args.model_path):
        print(f'エラー: モデルファイルが見つかりません: {args.model_path}')
        print('先に train_resin.py で学習を実行してください。')
        sys.exit(1)

    # 各フォルダに対して推論を実行
    for i, dir_name in enumerate(target_dirs, 1):
        image_dir = os.path.join(RESIN_DIR, dir_name)
        if not os.path.isdir(image_dir):
            print(f'[{i}/{len(target_dirs)}] スキップ（フォルダなし）: {image_dir}')
            continue

        output_dir = os.path.join(args.output_dir, dir_name)

        print(f'[{i}/{len(target_dirs)}] 推論中: {dir_name}')
        print(f'  入力: {image_dir}')
        print(f'  出力: {output_dir}')

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, 'dinomaly_inference.py'),
            '--image_dir', image_dir,
            '--model_path', args.model_path,
            '--encoder_weight', args.encoder_weight,
            '--output_dir', output_dir,
            '--image_size', str(args.image_size),
            '--crop_size', str(args.crop_size),
            '--batch_size', str(args.batch_size),
        ]

        if args.threshold is not None:
            cmd.extend(['--threshold', str(args.threshold)])
        if args.save_npy:
            cmd.append('--save_npy')
        if args.no_heatmap:
            cmd.append('--no_heatmap')

        result = subprocess.run(cmd, cwd=SCRIPT_DIR)
        if result.returncode != 0:
            print(f'  エラー: {dir_name} の推論に失敗しました (returncode={result.returncode})')
        print()

    print('=== 全フォルダの推論が完了しました ===')
    print(f'結果出力先: {args.output_dir}')


if __name__ == '__main__':
    main()
