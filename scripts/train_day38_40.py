"""Train the small baseline, infer five validation images, report validation Dice/IoU."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse,csv,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from monai.losses import DiceCELoss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mri.pipeline import MRISliceDataset,build_model
from mri.metrics import binary_overlap


def evaluate(model,x,y):
    model.eval()
    with torch.inference_mode():
        probabilities=torch.sigmoid(model(x))
    predictions=probabilities>=.5
    metrics=[binary_overlap(p.numpy(),t.numpy()) for p,t in zip(predictions,y)]
    positive=[pair for pair,t in zip(metrics,y) if t.any()]
    return predictions,dict(mean_slice_dice=float(np.mean([r[0] for r in metrics])),
        mean_slice_iou=float(np.mean([r[1] for r in metrics])),
        positive_slice_dice=float(np.mean([r[0] for r in positive])),
        positive_slice_iou=float(np.mean([r[1] for r in positive]))),metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=40)
    args=parser.parse_args()
    if args.epochs<1:raise ValueError('epochs must be positive')
    torch.set_num_threads(2);torch.manual_seed(38);random.seed(38);np.random.seed(38)
    torch.use_deterministic_algorithms(True)
    splits_path=ROOT/'splits.json'
    splits=json.loads(splits_path.read_text())['splits']
    train_ids={r['patient_id'] for r in splits['train']}
    val_ids={r['patient_id'] for r in splits['validation']}
    test_ids={r['patient_id'] for r in splits['test']}
    assert not(train_ids&val_ids or train_ids&test_ids or val_ids&test_ids)
    def load(rows):
        pairs=list(MRISliceDataset(rows,ROOT))
        return torch.stack([p[0] for p in pairs]),torch.stack([p[1] for p in pairs])
    tx,ty=load(splits['train']);vx,vy=load(splits['validation'])
    loader=DataLoader(TensorDataset(tx,ty),batch_size=4,shuffle=True,generator=torch.Generator().manual_seed(38))
    model=build_model();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=DiceCELoss(sigmoid=True,squared_pred=False)
    output=ROOT/'results/day38_40';output.mkdir(parents=True,exist_ok=True)
    before_pred,before,_=evaluate(model,vx,vy)
    best=-1.;best_epoch=0;history=[];started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.
        for x,y in loader:
            optimizer.zero_grad();loss=criterion(model(x),y)
            if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
            loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(x)
        _,scores,_=evaluate(model,vx,vy)
        history.append(dict(epoch=epoch,train_loss=loss_sum/len(tx),**scores))
        if scores['positive_slice_dice']>best:
            best=scores['positive_slice_dice'];best_epoch=epoch
            torch.save(dict(model_state=model.state_dict(),epoch=epoch,seed=38,size=[128,128],threshold=.5,
                            split_sha256=hashlib.sha256(splits_path.read_bytes()).hexdigest()),output/'best_baseline.pt')
        if epoch==1 or epoch%5==0:print(json.dumps(history[-1]),flush=True)
    checkpoint=torch.load(output/'best_baseline.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    pred,after,metrics=evaluate(model,vx,vy)
    rows=[]
    for record,p,t,(dice,iou) in zip(splits['validation'],pred,vy,metrics):
        row=dict(image=record['image'],patient_id=record['patient_id'],reference_pixels=int(t.sum()),predicted_pixels=int(p.sum()),dice=dice,iou=iou)
        rows.append(row)
    with (output/'validation_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (output/'training_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    ordered=sorted(range(len(rows)),key=lambda i:int(Path(rows[i]['image']).stem.rsplit('_',1)[1]))
    selected=[ordered[i] for i in np.linspace(0,len(ordered)-1,5,dtype=int)]
    fig,axes=plt.subplots(5,4,figsize=(13,16),layout='constrained')
    for row,index in enumerate(selected):
        panels=(vx[index,1],vy[index,0],before_pred[index,0],pred[index,0])
        for col,panel in enumerate(panels):
            axes[row,col].imshow(panel,cmap='gray',vmin=None if col==0 else 0,vmax=None if col==0 else 1)
            axes[row,col].axis('off')
            if row==0:axes[row,col].set_title(('Normalized FLAIR','Manual ground truth','Untrained prediction','Trained prediction')[col])
        axes[row,0].text(0,-.03,Path(rows[index]['image']).stem.rsplit('_',1)[1],transform=axes[row,0].transAxes)
        axes[row,3].text(0,-.03,f"Dice {rows[index]['dice']:.3f} / IoU {rows[index]['iou']:.3f}",transform=axes[row,3].transAxes,fontsize=9)
        np.save(output/f'prediction_{row+1}.npy',pred[index,0].numpy().astype(np.uint8))
    fig.suptitle('Days 38–40 · Five validation slices: baseline inference\nTCGA-LGG / Mateusz Buda · Binary FLAIR abnormality · 128×128 · threshold 0.5',fontsize=14)
    fig.savefig(output/'five_predictions.png',dpi=130);plt.close(fig)
    summary=dict(device='cpu',epochs=args.epochs,best_epoch=best_epoch,selection='maximum positive-validation-slice mean Dice',
        training_slices=len(tx),training_patients=sorted(train_ids),validation_slices=len(vx),validation_patients=sorted(val_ids),
        test_used=False,threshold=.5,resolution=[128,128],seed=38,loss='MONAI DiceCELoss sigmoid=True',
        before_training=before,after_training=after,elapsed_seconds=round(time.perf_counter()-started,2),
        positive_validation_slices=int(vy.flatten(1).any(1).sum()),
        limitations='Initial training from random weights, not pretrained fine-tuning. Only one validation patient; validation used for checkpoint selection, so these are development scores, not independent test estimates. Empty prediction and reference score 1; other empty overlaps score 0. Binary FLAIR abnormality, not tumor subregions.')
    (output/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
