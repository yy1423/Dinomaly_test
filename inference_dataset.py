"""
カスタムデータセットに対して学習済みモデルで推論するスクリプト

指定したデータディレクトリ内の各フォルダに対して、
dinomaly_inference.py を使って異常スコアとヒートマップを出力する。

使い方:
  # 基本（データディレクトリとモデルパスを指定）
  python inference_dataset.py \
      --data_dir Dataset/resin \
      --model_path saved_results/dinomaly_resin/model_best.pth \
      --image_dirs 異物NG1 異物NG2 傷NG1

  # 全サブフォルダを対象にする
  python inference_dataset.py \
      --data_dir Dataset/mydata \
      --model_path saved_results/dinomaly_mydata/model_best.pth \
      --all

  # 閾値やその他オプションを指定
  python inference_dataset.py \
      --data_dir Dataset/resin \
      --model_path saved_results/dinomaly_resin/model_best.pth \
      --image_dirs 傷NG1 --threshold 0.5
"""

import os
import sys
import subprocess
import argparse


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ENCODER_WEIGHT = os.path.join(SCRIPT_DIR, 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')


def list_subdirs(directory):
    """ディレクトリ直下のサブフォルダ名一覧を取得"""
    if not os.path.isdir(directory):
        return []
    return sorted([
        d for d in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, d))
    ])


def main():
    parser = argparse.ArgumentParser(
        description='カスタムデータセットに対する Dinomaly 推論',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # データセット構成
    parser.add_argument('--data_dir', type=str, required=True,
                        help='データセットのルートディレクトリ (例: Dataset/resin)')
    parser.add_argument('--image_dirs', type=str, nargs='+', default=None,
                        help='推論対象フォルダ名（未指定かつ--allなしの場合はエラー）')
    parser.add_argument('--all', action='store_true',
                        help='data_dir内の全サブフォルダを推論対象にする')
    parser.add_argument('--model_path', type=str, required=True,
                        help='学習済みモデルパス')
    parser.add_argument('--encoder_weight', type=str, default=DEFAULT_ENCODER_WEIGHT,
                        help='DINOv3 ViT-B/16 事前学習重みパス')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='出力先ディレクトリ（未指定時は自動生成）')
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

    data_dir = os.path.abspath(args.data_dir)
    data_name = os.path.basename(data_dir)

    # 推論対象フォルダの決定
    if args.all:
        target_dirs = list_subdirs(data_dir)
    elif args.image_dirs is not None:
        target_dirs = args.image_dirs
    else:
        print('エラー: --image_dirs または --all を指定してください。')
        print(f'利用可能なフォルダ: {list_subdirs(data_dir)}')
        sys.exit(1)

    # 出力先の決定
    output_dir = args.output_dir or os.path.join(SCRIPT_DIR, 'inference_results', data_name)

    print(f'=== カスタムデータセット推論スクリプト ===\n')
    print(f'データ: {data_dir}')
    print(f'モデル: {args.model_path}')
    print(f'対象フォルダ: {target_dirs}')
    if args.threshold is not None:
        print(f'閾値: {args.threshold}')
    print()

    # モデルファイルの存在確認
    if not os.path.isfile(args.model_path):
        print(f'エラー: モデルファイルが見つかりません: {args.model_path}')
        print('先に train_dataset.py で学習を実行してください。')
        sys.exit(1)

    # 各フォルダに対して推論を実行
    for i, dir_name in enumerate(target_dirs, 1):
        image_dir = os.path.join(data_dir, dir_name)
        if not os.path.isdir(image_dir):
            print(f'[{i}/{len(target_dirs)}] スキップ（フォルダなし）: {image_dir}')
            continue

        folder_output_dir = os.path.join(output_dir, dir_name)

        print(f'[{i}/{len(target_dirs)}] 推論中: {dir_name}')
        print(f'  入力: {image_dir}')
        print(f'  出力: {folder_output_dir}')

        cmd = [
            sys.executable, os.path.join(SCRIPT_DIR, 'dinomaly_inference.py'),
            '--image_dir', image_dir,
            '--model_path', args.model_path,
            '--encoder_weight', args.encoder_weight,
            '--output_dir', folder_output_dir,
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
    print(f'結果出力先: {output_dir}')


if __name__ == '__main__':
    main()
