"""Fetch the original public archive used by the full-cohort protocol."""
from pathlib import Path
import subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1]
archive=(ROOT/'../../work/lgg-full.zip').resolve();archive.parent.mkdir(parents=True,exist_ok=True)
subprocess.run(['curl','--fail','--location','--retry','2','--max-time','900','https://www.kaggle.com/api/v1/datasets/download/mateuszbuda/lgg-mri-segmentation','--output',str(archive)],check=True)
print(archive)

assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'cac105de01272f0ca28dc56178f8d164a7df85d118a5b4baca388d6bcb4e854e', 'Archive differs from audited release; do not reuse the recorded evaluation protocol silently'
