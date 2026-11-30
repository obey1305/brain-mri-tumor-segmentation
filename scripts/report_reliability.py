"""Descriptive frozen-model control and transparent final cohort report."""
from pathlib import Path
import sys,json,csv,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mri.pipeline import preprocess_pair,build_model
from mri.metrics import binary_overlap
from mri.reliability import summarize
OUT=ROOT/'results/reliability'

def load(path):
 model=build_model();model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['model_state']);model.eval();return model

def main():
 torch.set_num_threads(2)
 report=json.loads((ROOT/'RELIABILITY_RESULTS.json').read_text())
 rows=list(csv.DictReader((OUT/'test_per_slice.csv').open()))
 old=load(ROOT/'models/historical_5patient.pt');new=load(OUT/'cohort_model.pt')
 baseline=[];empty_control=[];blanks=0;panels=[];seen=set()
 for row in rows:
  image=tifffile.imread(ROOT/'data/full'/row['image']);mask=tifffile.imread(ROOT/'data/full'/row['image'].replace('.tif','_mask.tif'))
  x,y=preprocess_pair(image,mask);blank=bool(np.ptp(image)==0);blanks+=blank
  with torch.inference_mode():p=(torch.sigmoid(old(x[None]))[0]>=.5).numpy()
  t=y.numpy().astype(bool);d,j=binary_overlap(p,t)
  empty_d,empty_j=binary_overlap(np.zeros_like(t),t)
  empty_control.append(dict(patient_id=row['patient_id'],image=row['image'],dice=empty_d,iou=empty_j,reference_pixels=int(t.sum()),predicted_pixels=0,fp=0,fn=int(t.sum())))
  baseline.append(dict(patient_id=row['patient_id'],image=row['image'],dice=d,iou=j,reference_pixels=int(t.sum()),predicted_pixels=int(p.sum()),fp=int((p&~t).sum()),fn=int((~p&t).sum())))
  if row['patient_id'] not in seen and t.any() and len(panels)<5:
   with torch.inference_mode():n=(torch.sigmoid(new(x[None]))[0,0]>=.5).numpy()
   panels.append((row['patient_id'],x[1].numpy(),t[0],p[0],n));seen.add(row['patient_id'])
 report['historical_baseline_same_new_test']=summarize(baseline)
 report['test_blank_input_slices']=blanks
 report['all_background_control']=summarize(empty_control)
 report['historical_comparison_note']='Both models frozen before comparison. Historical 200-epoch model used only three patients; candidate uses 90. No same-patient accuracy comparison to earlier single-patient results is claimed.'
 report['test_nonblank_slice_dice']=float(np.mean([float(r['dice']) for r in rows if np.ptp(tifffile.imread(ROOT/'data/full'/r['image']))>0]))
 (ROOT/'RELIABILITY_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
 fig,axes=plt.subplots(5,4,figsize=(12,15),layout='constrained')
 for i,(patient,image,gt,oldmask,newmask) in enumerate(panels):
  for j,a in enumerate((image,gt,oldmask,newmask)):
   axes[i,j].imshow(a,cmap='gray');axes[i,j].axis('off')
   if i==0:axes[i,j].set_title(('FLAIR','Manual mask','Historical model','Full-cohort model')[j])
  axes[i,0].text(0,-.03,patient,transform=axes[i,0].transAxes,fontsize=7)
 fig.suptitle('Five annotated examples from new test patients · illustrative, not representative selection\nTCGA-LGG / Mateusz Buda · 128×128 · Binary FLAIR abnormalities')
 fig.savefig(OUT/'test_examples.png',dpi=120);plt.close(fig)
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
