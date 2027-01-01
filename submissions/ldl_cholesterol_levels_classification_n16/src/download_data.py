
import argparse
import datetime
import os
import sys
import urllib.request

BASE = 'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt'
FILES = ['DEMO_L', 'BMX_L', 'TRIGLY_L', 'TCHOL_L', 'HDL_L', 'SMQ_L', 'PAQ_L', 'SLQ_L', 'BPXO_L', 'BIOPRO_L']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/raw')

    # Tránh lỗi khi chạy trực tiếp trên Colab/Jupyter notebook
    # Nếu đang chạy trong môi trường tương tác, không đọc sys.argv mặc định của Jupyter
    if 'ipykernel' in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = []
    for name in FILES:
        url = BASE.format(name=name)
        dest = os.path.join(args.out, f'{name}.xpt')
        print(f'Tải {url}')
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
            f.write(r.read())
        log.append(f'{datetime.datetime.now().isoformat(timespec="seconds")}\t{url}\t{os.path.getsize(dest)} bytes')
    with open(os.path.join(args.out, 'download_log.txt'), 'w') as f:
        f.write('\n'.join(log) + '\n')
    print('Xong. Nhật ký:', os.path.join(args.out, 'download_log.txt'))


if __name__ == '__main__':
    main()
