"""Inspect five slices, persist patient-level splits, and smoke-test a baseline."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mri.pipeline import preprocess_pair,split_patients,build_model,MRISliceDataset


def main():
    torch.manual_seed(37)
    torch.set_num_threads(2)
    records=[]
    for path in sorted((ROOT/'data/raw').glob('*_mask.tif')):
        image=path.with_name(path.name.replace('_mask',''))
        if not image.is_file():raise FileNotFoundError(image)
        records.append(dict(patient_id=image.stem.rsplit('_',1)[0],image=str(image.relative_to(ROOT)),mask=str(path.relative_to(ROOT))))
    splits=split_patients(records)
    output=ROOT/'results/day34_37'
    output.mkdir(parents=True,exist_ok=True)
    (ROOT/'splits.json').write_text(json.dumps(dict(seed=36,group_by='patient_id',splits=splits),indent=2)+'\n')
    patients=sorted({r['patient_id'] for r in records})
    chosen=[]
    for patient in patients[:5]:
        rows=[r for r in records if r['patient_id']==patient]
        # Pick one annotated slice per patient for visualization only; preserve every slice in splits.
        chosen.append(max(rows,key=lambda r:np.count_nonzero(tifffile.imread(ROOT/r['mask']))))
    fig,axes=plt.subplots(5,3,figsize=(11,17),layout='constrained')
    for i,row in enumerate(chosen):
        image=tifffile.imread(ROOT/row['image']); mask=tifffile.imread(ROOT/row['mask'])>0
        processed,target=preprocess_pair(image,mask)
        axes[i,0].imshow(image[...,1],cmap='gray')
        axes[i,1].imshow(mask,cmap='gray',vmin=0,vmax=1)
        axes[i,2].imshow(processed[1],cmap='gray')
        for j,title in enumerate(('Original FLAIR','Manual abnormality mask','Normalized / resized 128×128')):
            axes[i,j].set_title(title if i==0 else '')
            axes[i,j].axis('off')
        axes[i,0].text(0,-.03,row['patient_id']+' / '+Path(row['image']).stem.rsplit('_',1)[-1],transform=axes[i,0].transAxes,fontsize=8)
    fig.suptitle('Days 34–35 · Five patients: MRI, ground truth, preprocessing\nManual FLAIR-abnormality masks, not model predictions · TCGA-LGG / Mateusz Buda',fontsize=13)
    fig.savefig(output/'five_mri_slices.png',dpi=130);plt.close(fig)
    model=build_model()
    loader=DataLoader(MRISliceDataset(splits['train'],ROOT),batch_size=2,shuffle=False)
    x,y=next(iter(loader)); logits=model(x)
    assert logits.shape==y.shape and torch.isfinite(logits).all()
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    summary=dict(patients=len(patients),pairs=len(records),splits={k:dict(patients=sorted({r['patient_id'] for r in v}),slices=len(v),positive_slices=sum(bool(np.any(tifffile.imread(ROOT/r['mask'])>0)) for r in v)) for k,v in splits.items()},
                 input_shape=list(x.shape),output_shape=list(logits.shape),parameters=sum(p.numel() for p in model.parameters()),smoke_loss=float(loss.detach()),
                 status='Random initialization; forward/backward smoke check only. No training, validation or test performance evaluation.')
    (output/'baseline_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
