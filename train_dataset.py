"""
カスタムデータセットを使って Dinomaly を学習するスクリプト

任意のフォルダ構成から MVTec 形式のシンボリックリンクツリーを作成し、
dinomaly_custom.py で学習を実行する。

使い方:
  # 基本（学習フォルダとテストフォルダを指定）
  python train_dataset.py --data_dir Dataset/resin \
      --train_dirs OK 手持ちVerOK \
      --test_dirs 異物NG1 異物NG2 傷NG1 傷NG2 \
      --save_name dinomaly_resin

  # テスト用正常画像の元フォルダと枚数を指定
  python train_dataset.py --data_dir Dataset/resin \
      --train_dirs OK \
      --test_dirs 異物NG1 \
      --test_good_source OK --test_good_count 30

  # 学習パラメータの指定
  python train_dataset.py --data_dir Dataset/mydata \
      --train_dirs good \
      --test_dirs defect1 defect2 \
      --total_iters 10000 --batch_size 8
"""

import os
import sys
import shutil
import argparse
import subprocess
import glob


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

IMG_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.JPG')


def glob_images(directory):
    """ディレクトリ内の画像ファイルを取得"""
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(files)


def prepare_symlinks(data_dir, prepared_dir, train_dirs, test_dirs,
                     test_good_source, test_good_count):
    """MVTec形式のシンボリックリンクツリーを作成"""
    if os.path.exists(prepared_dir):
        shutil.rmtree(prepared_dir)

    # --- train/good: 指定フォルダを統合（ファイル単位でシンボリックリンク） ---
    train_good_dir = os.path.join(prepared_dir, 'train', 'good')
    os.makedirs(train_good_dir, exist_ok=True)

    total_train = 0
    for src_name in train_dirs:
        src_dir = os.path.join(data_dir, src_name)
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
        print(f'  {src_name} ({len(images)}枚) -> train/good')

    # --- test/good: 指定フォルダから一部を正常テスト画像として使用 ---
    if test_good_source and test_good_count > 0:
        test_good_dir = os.path.join(prepared_dir, 'test', 'good')
        os.makedirs(test_good_dir, exist_ok=True)

        good_src_dir = os.path.join(data_dir, test_good_source)
        if os.path.isdir(good_src_dir):
            good_images = glob_images(good_src_dir)
            test_good_images = good_images[:test_good_count]
            for img_path in test_good_images:
                fname = os.path.basename(img_path)
                dest = os.path.join(test_good_dir, fname)
                os.symlink(os.path.abspath(img_path), dest)
            print(f'  {test_good_source} (先頭{len(test_good_images)}枚) -> test/good')
        else:
            print(f'[警告] テスト正常画像のソースが見つかりません: {good_src_dir}')

    # --- test/異常フォルダ ---
    for src_name in test_dirs:
        src = os.path.join(data_dir, src_name)
        dest = os.path.join(prepared_dir, 'test', src_name)
        if not os.path.isdir(src):
            print(f'[警告] ソースディレクトリが見つかりません: {src}')
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.symlink(os.path.abspath(src), dest)
        n_files = len(os.listdir(src))
        print(f'  {src_name} ({n_files}枚) -> test/{src_name}')

    print(f'\n学習画像合計: {total_train}枚')
    print(f'MVTec形式データ準備完了: {prepared_dir}')


def main():
    parser = argparse.ArgumentParser(
        description='カスタムデータセットを使った Dinomaly 学習',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    # データセット構成
    parser.add_argument('--data_dir', type=str, required=True,
                        help='データセットのルートディレクトリ (例: Dataset/resin)')
    parser.add_argument('--train_dirs', type=str, nargs='+', required=True,
                        help='学習用正常画像フォルダ名（複数指定可）')
    parser.add_argument('--test_dirs', type=str, nargs='+', required=True,
                        help='テスト用異常画像フォルダ名（複数指定可）')
    parser.add_argument('--test_good_source', type=str, default=None,
                        help='テスト用正常画像の取得元フォルダ名（未指定時はtest/goodなし）')
    parser.add_argument('--test_good_count', type=int, default=30,
                        help='テスト用正常画像の枚数 (デフォルト: 30)')
    parser.add_argument('--prepared_dir', type=str, default=None,
                        help='MVTec形式のシンボリックリンク出力先（未指定時は自動生成）')
    parser.add_argument('--save_name', type=str, default=None,
                        help='モデル保存名（未指定時はデータディレクトリ名から自動生成）')

    # 学習パラメータ
    parser.add_argument('--total_iters', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--crop_size', type=int, default=448)
    parser.add_argument('--eval_interval', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--encoder_weight', type=str,
                        default=os.path.join(SCRIPT_DIR, 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'))
    args = parser.parse_args()

    # データディレクトリを絶対パスに変換
    data_dir = os.path.abspath(args.data_dir)
    data_name = os.path.basename(data_dir)

    # 自動生成されるパスの決定
    save_name = args.save_name or f'dinomaly_{data_name}'
    prepared_dir = args.prepared_dir or os.path.join(SCRIPT_DIR, 'Dataset', f'{data_name}_prepared')

    print(f'=== カスタムデータセット学習スクリプト ===\n')
    print(f'データ: {data_dir}')
    print(f'学習フォルダ: {args.train_dirs}')
    print(f'テストフォルダ: {args.test_dirs}')
    print(f'保存名: {save_name}')
    print()

    # シンボリックリンクツリーを作成
    print('[1] MVTec形式のディレクトリ構造を準備...')
    prepare_symlinks(data_dir, prepared_dir, args.train_dirs, args.test_dirs,
                     args.test_good_source, args.test_good_count)

    # dinomaly_custom.py を呼び出す
    print(f'\n[2] 学習開始 (iters={args.total_iters}, batch={args.batch_size})')
    cmd = [
        sys.executable, os.path.join(SCRIPT_DIR, 'dinomaly_custom.py'),
        '--data_path', prepared_dir,
        '--encoder_weight', args.encoder_weight,
        '--total_iters', str(args.total_iters),
        '--batch_size', str(args.batch_size),
        '--image_size', str(args.image_size),
        '--crop_size', str(args.crop_size),
        '--eval_interval', str(args.eval_interval),
        '--lr', str(args.lr),
        '--save_name', save_name,
    ]
    print(f'実行コマンド: {" ".join(cmd)}\n')

    result = subprocess.run(cmd, cwd=SCRIPT_DIR)
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
