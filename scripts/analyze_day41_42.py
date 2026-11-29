"""Compare validation predictions with manual annotations and quantify errors."""
from pathlib import Path
import sys,json,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mri.pipeline import build_model,MRISliceDataset
model=build_model();model.load_state_dict(torch.load(ROOT/'results/day38_40/best_baseline.pt',weights_only=True)['model_state']);model.eval()
rows=json.loads((ROOT/'splits.json').read_text())['splits']['validation'];data=list(MRISliceDataset(rows,ROOT))
with torch.inference_mode(): predictions=torch.sigmoid(model(torch.stack([x for x,y in data])))[:,0].numpy()>=.5
out=ROOT/'results/day41_42';out.mkdir(parents=True,exist_ok=True)
records=[];fig,axes=plt.subplots(3,4,figsize=(12,10),layout='constrained')
for ax,row,(x,y),p in zip(axes.flat,rows,data,predictions):
 t=y[0].numpy()>0;tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
 records.append(dict(image=row['image'],true_positive_pixels=tp,false_positive_pixels=fp,false_negative_pixels=fn,reference_pixels=int(t.sum()),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None))
 ax.imshow(x[1],cmap='gray');rgba=np.zeros((*p.shape,4));rgba[p&t]=(0,1,0,.7);rgba[p&~t]=(1,0,0,.7);rgba[~p&t]=(0,.5,1,.7);ax.imshow(rgba);ax.axis('off');ax.set_title(Path(row['image']).stem.rsplit('_',1)[-1]+f' | FP {fp} FN {fn}',fontsize=9)
fig.suptitle('Validation error comparison · Green: overlap · Red: false positive · Blue: missed annotation\nManual FLAIR abnormalities; development model, not clinical tumor diagnosis',fontsize=12)
fig.savefig(out/'error_comparison.png',dpi=140);plt.close(fig)
with (out/'error_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
summary=dict(slices=len(records),false_positive_pixels=sum(r['false_positive_pixels'] for r in records),false_negative_pixels=sum(r['false_negative_pixels'] for r in records),negative_slices=sum(r['reference_pixels']==0 for r in records),negative_slices_with_false_positives=sum(r['reference_pixels']==0 and r['false_positive_pixels']>0 for r in records))
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
