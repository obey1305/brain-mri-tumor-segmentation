"""Add four patients to the initial one-patient inspection subset."""
import json
from concurrent.futures import ThreadPoolExecutor
from download_data import ROOT, fetch


def main():
    source_files=json.loads((ROOT/'subset_files.json').read_text())
    names=[path.rsplit('/',1)[-1] for path in source_files]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=list(pool.map(fetch,names))
    manifest=ROOT/'data/manifest.json'
    previous=json.loads(manifest.read_text()) if manifest.exists() else []
    merged={record['file']:record for record in previous+records}
    manifest.write_text(json.dumps(list(merged.values()),indent=2)+'\n')
    print(f'Added {len(records)//2} pairs from four additional patients; total {len(merged)//2} pairs')


if __name__=='__main__':main()
