"""
Dataset/resin のデータを使って Dinomaly を学習するスクリプト

ディレクトリ構成:
  Dataset/resin/
    OK/             → 学習用正常画像 (train/good)
    手持ちVerOK/     → 学習用正常画像 (train/good) ※OKと統合
    異物NG1/         → テスト用異常画像 (test/異物NG1)
    異物NG2/         → テスト用異常画像 (test/異物NG2)
    傷NG1/           → テスト用異常画像 (test/傷NG1)
    傷NG2/           → テスト用異常画像 (test/傷NG2)
    手持ち傷NG/       → テスト用異常画像 (test/手持ち傷NG)

OKと手持ちVerOKを統合して学習データとし、NGフォルダをテストデータとして使います。
テスト用正常画像(test/good)はOKから一部を流用します。

使い方:
  python train_resin.py
  python train_resin.py --total_iters 10000 --batch_size 8
"""

import os
import sys
import shutil
import argparse
import subprocess
import glob


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESIN_DIR = os.path.join(SCRIPT_DIR, 'Dataset', 'resin')
PREPARED_DIR = os.path.join(SCRIPT_DIR, 'Dataset', 'resin_手持ちVerOK')

IMG_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.JPG')

# 学習用正常画像として統合するフォルダ
TRAIN_DIRS = ['手持ちVerOK']  #['OK', '手持ちVerOK'], ['OK']

# テスト用異常画像
TEST_MAPPING = {
    'test/異物NG1': '異物NG1',
    'test/異物NG2': '異物NG2',
    'test/傷NG1': '傷NG1',
    'test/傷NG2': '傷NG2',
    'test/手持ち傷NG': '手持ち傷NG',
}

# テスト用正常画像としてOKから使う枚数
TEST_GOOD_COUNT = 30


def glob_images(directory):
    """ディレクトリ内の画像ファイルを取得"""
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(files)


def prepare_symlinks():
    """MVTec形式のシンボリックリンクツリーを作成"""
    if os.path.exists(PREPARED_DIR):
        shutil.rmtree(PREPARED_DIR)

    # --- train/good: OKと手持ちVerOKを統合（ファイル単位でシンボリックリンク） ---
    train_good_dir = os.path.join(PREPARED_DIR, 'train', 'good')
    os.makedirs(train_good_dir, exist_ok=True)

    total_train = 0
    for src_name in TRAIN_DIRS:
        src_dir = os.path.join(RESIN_DIR, src_name)
        if not os.path.isdir(src_dir):
            print(f'[警告] ソースディレクトリが見つかりません: {src_dir}')
            continue
        images = glob_images(src_dir)
        for img_path in images:
            # ファイル名の衝突を避けるためプレフィックスを付与
            fname = f'{src_name}_{os.path.basename(img_path)}'
            dest = os.path.join(train_good_dir, fname)
            os.symlink(os.path.abspath(img_path), dest)
            total_train += 1
        print(f'  {src_name} ({len(images)}枚) → train/good')

    # --- test/good: OKから一部を正常テスト画像として使用 ---
    test_good_dir = os.path.join(PREPARED_DIR, 'test', 'good')
    os.makedirs(test_good_dir, exist_ok=True)

    ok_images = glob_images(os.path.join(RESIN_DIR, 'OK'))
    test_good_images = ok_images[:TEST_GOOD_COUNT]
    for img_path in test_good_images:
        fname = os.path.basename(img_path)
        dest = os.path.join(test_good_dir, fname)
        os.symlink(os.path.abspath(img_path), dest)
    print(f'  OK (先頭{len(test_good_images)}枚) → test/good')

    # --- test/異常フォルダ ---
    for dest_rel, src_name in TEST_MAPPING.items():
        src = os.path.join(RESIN_DIR, src_name)
        dest = os.path.join(PREPARED_DIR, dest_rel)
        if not os.path.isdir(src):
            print(f'[警告] ソースディレクトリが見つかりません: {src}')
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.symlink(os.path.abspath(src), dest)
        n_files = len(os.listdir(src))
        print(f'  {src_name} ({n_files}枚) → {dest_rel}')

    print(f'\n学習画像合計: {total_train}枚')
    print(f'MVTec形式データ準備完了: {PREPARED_DIR}')


def main():
    parser = argparse.ArgumentParser(description='Dataset/resin を使った Dinomaly 学習')
    parser.add_argument('--total_iters', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--eval_interval', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--save_name', type=str, default='dinomaly_resin_手持ちVerOK')
    parser.add_argument('--encoder_weight', type=str,
                        default=os.path.join(SCRIPT_DIR, 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'))
    args = parser.parse_args()

    print('=== Dataset/resin 学習スクリプト ===\n')

    # シンボリックリンクツリーを作成
    print('[1] MVTec形式のディレクトリ構造を準備...')
    prepare_symlinks()

    # dinomaly_custom.py を呼び出す
    print(f'\n[2] 学習開始 (iters={args.total_iters}, batch={args.batch_size})')
    cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, 'dinomaly_custom.py'),
        '--data_path', PREPARED_DIR,
        '--encoder_weight', args.encoder_weight,
        '--total_iters', str(args.total_iters),
        '--batch_size', str(args.batch_size),
        '--image_size', str(args.image_size),
        '--crop_size', str(args.crop_size),
        '--eval_interval', str(args.eval_interval),
        '--lr', str(args.lr),
        '--save_name', args.save_name,
    ]
    print(f'実行コマンド: {" ".join(cmd)}\n')

    result = subprocess.run(cmd, cwd=SCRIPT_DIR)
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
