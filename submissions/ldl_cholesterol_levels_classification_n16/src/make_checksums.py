
import argparse
import hashlib
import os
import sys


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--out', default='data/CHECKSUMS.txt')

    # Tránh lỗi khi chạy trực tiếp trên môi trường tương tác Colab / Jupyter Notebook
    if 'ipykernel' in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    lines = [f'{sha256(os.path.join(args.raw, n))}  {n}'
             for n in sorted(os.listdir(args.raw)) if n.lower().endswith('.xpt')]
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
