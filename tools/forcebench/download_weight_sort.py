"""Resume the pinned public export by URL and verify its official hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

ROOT = Path('/home/lcy/code/civi/data/forcebench_weight_sort/source')
REV = 'f71f06cde9d0337fce67321ea1ec5c8f90097314'
BASE = f'https://huggingface.co/datasets/hanxuan2003/ForceBench/resolve/{REV}/'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(item):
    path = ROOT / item['path']
    if path.is_file() and path.stat().st_size == item['bytes'] and digest(path) == item['sha256']:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.direct_partial')
    for attempt in range(8):
        try:
            with urlopen(BASE + item['path'], timeout=90) as response, temp.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if temp.stat().st_size != item['bytes'] or digest(temp) != item['sha256']:
                raise ValueError(f'Checksum mismatch: {item["path"]}')
            os.replace(temp, path)
            print('downloaded', item['path'], flush=True)
            return
        except Exception as error:
            print('retry', attempt + 1, item['path'], str(error), flush=True)
            if attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))


def main():
    manifest = json.loads((ROOT/'checksums.json').read_text())['files']
    entries = [x for x in manifest if x['path'].startswith('tasks/weight_sort/')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, entries))
    print('VERIFIED', len(entries), 'files', REV, flush=True)


if __name__ == '__main__':
    main()
