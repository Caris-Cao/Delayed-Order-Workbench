"""把 Olist 公开数据集的五张 CSV 下载到脚本旁的 data/。"""

import csv
import shutil
import ssl
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile


DATA_DIR = Path(__file__).resolve().parent / 'data'
GITHUB = 'https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/'
KAGGLE = 'https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce/'
SOURCES = (('GitHub', GITHUB), ('Kaggle', KAGGLE))
TIMEOUT = 25
ATTEMPTS = 3

# 数据行数不含表头，用于识别旧版脚本可能留下的半份 CSV。
FILES = {
    'orders.csv': ('olist_orders_dataset.csv', 'order_id', 99_441),
    'reviews.csv': ('olist_order_reviews_dataset.csv', 'review_id', 99_224),
    'customers.csv': ('olist_customers_dataset.csv', 'customer_id', 99_441),
    'order_items.csv': ('olist_order_items_dataset.csv', 'order_item_id', 112_650),
    'sellers.csv': ('olist_sellers_dataset.csv', 'seller_id', 3_095),
}


def check_csv(path: Path, required_column: str, expected_rows: int) -> None:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if required_column not in header:
            raise ValueError(f'CSV 表头缺少 {required_column}')
        row_count = 0
        for row_count, row in enumerate(reader, start=1):
            if len(row) != len(header):
                raise ValueError(f'第 {row_count} 条数据的列数与表头不一致')
    if row_count != expected_rows:
        raise ValueError(f'收到 {row_count:,} 行，预期 {expected_rows:,} 行')


def download_csv(url: str, remote: str, staged_csv: Path) -> None:
    with urlopen(url + remote, timeout=TIMEOUT) as response, staged_csv.open('wb') as output:
        shutil.copyfileobj(response, output)

    # Kaggle 的单文件接口可能返回原始 CSV，也可能返回 ZIP。
    if is_zipfile(staged_csv):
        extracted = staged_csv.with_suffix('.unpacked')
        with ZipFile(staged_csv) as archive:
            with archive.open(remote) as member, extracted.open('wb') as output:
                shutil.copyfileobj(member, output)
        extracted.replace(staged_csv)


def ensure_csv(local: str, remote: str, column: str, rows: int) -> None:
    dest = DATA_DIR / local
    if dest.exists():
        try:
            check_csv(dest, column, rows)
        except (ValueError, csv.Error) as error:
            print(f'需要重新下载 {local}：{error}', flush=True)
        else:
            print(f'已校验，跳过：{local}', flush=True)
            return

    last_error = ''
    unavailable_sources = set()
    with TemporaryDirectory(prefix='.olist-', dir=DATA_DIR) as folder:
        staged_csv = Path(folder) / local
        for attempt in range(1, ATTEMPTS + 1):
            for source, url in SOURCES:
                if source in unavailable_sources:
                    continue
                print(f'下载 {local}：{source}（第 {attempt}/{ATTEMPTS} 轮）', flush=True)
                try:
                    download_csv(url, remote, staged_csv)
                    check_csv(staged_csv, column, rows)
                except (URLError, ConnectionError, TimeoutError, ssl.SSLError, HTTPException,
                        BadZipFile, KeyError, ValueError, csv.Error) as error:
                    last_error = f'{source}：{error}'
                    print(f'  本次未完成：{last_error}', flush=True)
                    if isinstance(error, HTTPError) and error.code in (400, 401, 403, 404):
                        unavailable_sources.add(source)
                else:
                    staged_csv.replace(dest)
                    print(f'  完成：{local}（{rows:,} 行）', flush=True)
                    return
            if len(unavailable_sources) == len(SOURCES):
                break
            if attempt < ATTEMPTS:
                time.sleep(2 ** (attempt - 1))

    raise SystemExit(f'下载失败：{local}。{last_error}。重新运行时会跳过已校验的文件。')


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for local, (remote, column, rows) in FILES.items():
        ensure_csv(local, remote, column, rows)
    print(f'\n数据就绪，目录：{DATA_DIR}', flush=True)


if __name__ == '__main__':
    main()
