"""Reusable 2D MRI baseline components; no pretrained weights or clinical claims."""
import random
from pathlib import Path
import numpy as np
import tifffile
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from monai.networks.nets import UNet


def preprocess_pair(image,mask,size=(128,128)):
    """Per-sequence nonzero z-score; bilinear MRI and nearest-neighbor binary mask resize.

    Normalization uses only the supplied image, never dataset/test-set statistics.
    Channel order is pre-contrast, FLAIR, post-contrast. Return float32 C×H×W tensors.
    """
    image=np.asarray(image)
    mask=np.asarray(mask)
    if image.ndim!=3 or image.shape[-1]!=3 or mask.shape!=image.shape[:2]:
        raise ValueError('Expected H×W×3 MRI and matching H×W mask')
    if not image.size or not np.isfinite(image).all() or not np.isfinite(mask).all():
        raise ValueError('Images and masks must be nonempty and finite')
    if not set(np.unique(mask)).issubset({0,1,255}):
        raise ValueError('Expected binary mask encoded as 0/1 or 0/255')
    if len(size)!=2 or any(not isinstance(v,int) or v<=0 for v in size):
        raise ValueError('Resize dimensions must be positive integers')
    normalized=np.zeros_like(image,dtype=np.float32)
    for c in range(3):
        channel=image[...,c].astype(np.float32)
        foreground=channel!=0
        if foreground.any():
            values=channel[foreground]
            normalized[...,c][foreground]=(values-values.mean())/max(float(values.std()),1e-6)
    x=torch.from_numpy(normalized.transpose(2,0,1).copy())
    y=torch.from_numpy((mask>0).astype(np.float32))[None]
    x=F.interpolate(x[None],size=size,mode='bilinear',align_corners=False)[0]
    y=F.interpolate(y[None],size=size,mode='nearest')[0]
    return x.contiguous(),y.contiguous()


def split_patients(records,seed=36):
    """Seeded approximately 60/20/20 partition of patient IDs, never individual slices."""
    patients=sorted({row['patient_id'] for row in records})
    if len(patients)<3:
        raise ValueError('At least three distinct patients are required')
    random.Random(seed).shuffle(patients)
    n_test=max(1,round(len(patients)*0.2))
    n_val=max(1,round(len(patients)*0.2))
    assignments={p:'test' if i<n_test else 'validation' if i<n_test+n_val else 'train' for i,p in enumerate(patients)}
    return {split:[dict(row) for row in records if assignments[row['patient_id']]==split]
            for split in ('train','validation','test')}


def build_model():
    """Small randomly initialized MONAI 2D U-Net; output one logit per pixel."""
    return UNet(spatial_dims=2,in_channels=3,out_channels=1,
                channels=(16,32,64),strides=(2,2),num_res_units=1,norm='INSTANCE')


class MRISliceDataset(Dataset):
    def __init__(self,records,root,size=(128,128)):
        self.records=records
        self.root=Path(root)
        self.size=size

    def __len__(self):
        return len(self.records)

    def __getitem__(self,index):
        row=self.records[index]
        return preprocess_pair(tifffile.imread(self.root/row['image']),
                               tifffile.imread(self.root/row['mask']),self.size)
