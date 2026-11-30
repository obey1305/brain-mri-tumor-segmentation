"""Original-resolution inference and persistent per-upload result state."""
import numpy as np
import torch
from torch.nn import functional as F
from mri.pipeline import preprocess_pair


def sync_upload(state,key):
    if state.get('upload_key')!=key:
        state['upload_key']=key
        state.pop('prediction',None)
        state.pop('confirmed_modalities',None)


def predict_mask(model,image,threshold=.5):
    x,_=preprocess_pair(image,np.zeros(image.shape[:2],dtype=np.uint8))
    model.eval()
    with torch.inference_mode():
        probabilities=torch.sigmoid(model(x[None]))
        probabilities=F.interpolate(probabilities,size=image.shape[:2],mode='bilinear',align_corners=False)[0,0]
    return (probabilities.numpy()>=threshold).astype(np.uint8)
