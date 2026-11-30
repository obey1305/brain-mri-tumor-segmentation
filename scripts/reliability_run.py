"""Full-cohort, preregistered three-fold development and frozen-test run."""
from pathlib import Path
import sys,zipfile,json,hashlib,csv,random,time,copy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,tifffile,torch
from torch.utils.data import TensorDataset,DataLoader
from monai.losses import DiceCELoss
from mri.pipeline import preprocess_pair,build_model
from mri.metrics import binary_overlap
from mri.reliability import partition_patients,summarize
OUT=ROOT/'results/reliability';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261130

def score(model,x,y,indices,records):
 model.eval();rows=[]
 with torch.inference_mode():
  for start in range(0,len(indices),16):
   ids=indices[start:start+16];pred=(torch.sigmoid(model(x[ids]))>=.5).numpy()
   for index,p,t in zip(ids,pred,y[ids].numpy()):
    d,j=binary_overlap(p,t);p=p.astype(bool);t=t.astype(bool)
    rows.append(dict(patient_id=records[index]['patient_id'],image=records[index]['image'],dice=d,iou=j,
       reference_pixels=int(t.sum()),predicted_pixels=int(p.sum()),fp=int((p&~t).sum()),fn=int((~p&t).sum())))
 return rows

def train(x,y,train_ids,val_ids,records,epochs,seed,label):
 torch.manual_seed(seed);model=build_model();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
 loss_fn=DiceCELoss(sigmoid=True)
 loader=DataLoader(TensorDataset(x[train_ids],y[train_ids]),batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(seed))
 best=-1;best_epoch=0;best_state=None;history=[]
 for epoch in range(1,epochs+1):
  model.train();total=0
  for a,b in loader:
   optimizer.zero_grad();loss=loss_fn(model(a),b)
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward();optimizer.step();total+=float(loss.detach())*len(a)
  record=dict(epoch=epoch,loss=total/len(train_ids))
  if val_ids:
   validation=score(model,x,y,val_ids,records);value=float(np.mean([r['dice'] for r in validation]));record['validation_dice']=value
   if value>best:best=value;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
  history.append(record);print(label,json.dumps(record),flush=True)
 if best_state is not None:model.load_state_dict(best_state)
 (OUT/f'{label}_history.json').write_text(json.dumps(history,indent=2))
 return model,best_epoch

def main():
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);random.seed(SEED);np.random.seed(SEED)
 archive=ROOT/'../../work/lgg-full.zip';raw=ROOT/'data/full';raw.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for member in z.infolist():
   if member.filename.endswith('.tif'):
    dest=raw/Path(member.filename).name
    if not dest.exists():dest.write_bytes(z.read(member))
 records=[];duplicates={};xs=[];ys=[];invalid=[]
 for mask_path in sorted(raw.glob('*_mask.tif')):
  image_path=mask_path.with_name(mask_path.name.replace('_mask',''));image=tifffile.imread(image_path);mask=tifffile.imread(mask_path)
  patient=image_path.stem.rsplit('_',1)[0]
  try:a,b=preprocess_pair(image,mask)
  except ValueError as exc:invalid.append(dict(image=image_path.name,error=str(exc)));continue
  key=hashlib.sha256(image.tobytes()).hexdigest()
  if np.ptp(image)>0:duplicates.setdefault(key,[]).append(patient)
  records.append(dict(patient_id=patient,image=image_path.name));xs.append(a);ys.append(b)
 old=json.loads((ROOT/'splits.json').read_text())['splits'];seen={r['patient_id'] for v in old.values() for r in v}
 partition=partition_patients([r['patient_id'] for r in records],seen)
 partition['source_archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
 (ROOT/'reliability_partition.json').write_text(json.dumps(partition,indent=2)+'\n')
 duplicate_groups=[sorted(set(v)) for v in duplicates.values() if len(set(v))>1]
 (OUT/'data_audit.json').write_text(json.dumps(dict(pairs=len(records),patients=len(set(r['patient_id'] for r in records)),invalid=invalid,cross_patient_nonconstant_duplicates=duplicate_groups),indent=2))
 if duplicate_groups:raise ValueError('Nonconstant images duplicated across patients; resolve before training')
 x=torch.stack(xs);y=torch.stack(ys);del xs,ys
 folds=[];best_epochs=[];all_oof=[]
 for fold,val_patients in enumerate(partition['validation_folds']):
  val=[i for i,r in enumerate(records) if r['patient_id'] in val_patients]
  tr=[i for i,r in enumerate(records) if r['patient_id'] in partition['development'] and r['patient_id'] not in val_patients]
  model,epoch=train(x,y,tr,val,records,10,SEED+fold,f'fold{fold+1}')
  rows=score(model,x,y,val,records);all_oof.extend(rows);folds.append(summarize(rows));best_epochs.append(epoch)
  (OUT/'fold_results.json').write_text(json.dumps(folds,indent=2))
 epochs=max(10,int(np.median(best_epochs)))
 config=dict(epochs=epochs,threshold=.5,selected_using='development folds only',fold_best_epochs=best_epochs)
 (OUT/'frozen_config.json').write_text(json.dumps(config,indent=2))
 tr=[i for i,r in enumerate(records) if r['patient_id'] in partition['development']]
 model,_=train(x,y,tr,[],records,epochs,SEED+10,'final')
 torch.save(dict(model_state=model.state_dict(),seed=SEED,size=[128,128],threshold=.5,epochs=epochs,
  partition_sha256=hashlib.sha256((ROOT/'reliability_partition.json').read_bytes()).hexdigest()),OUT/'cohort_model.pt')
 test=[i for i,r in enumerate(records) if r['patient_id'] in partition['test']]
 rows=score(model,x,y,test,records)
 for name,values in [('development_oof',all_oof),('test',rows)]:
  with (OUT/f'{name}_per_slice.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 report=dict(protocol='docs/RELIABILITY_PROTOCOL.md',development_folds=folds,development_oof=summarize(all_oof),test=summarize(rows),config=config,
 limitations='Same-source cohort validation, not external clinical validation. Development folds select epochs; test used once after freezing config. No reliability guarantee.')
 (ROOT/'RELIABILITY_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
