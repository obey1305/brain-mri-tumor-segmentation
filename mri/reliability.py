"""Patient-level partitioning, quality checks and cohort metrics."""
import random
import numpy as np


def partition_patients(patients,previously_seen,seed=20261130,test_count=20):
    patients=sorted(set(patients));candidates=[p for p in patients if p not in set(previously_seen)]
    if len(candidates)<test_count+3:raise ValueError('Insufficient unseen patients')
    random.Random(seed).shuffle(candidates)
    test=sorted(candidates[:test_count]);development=sorted(set(patients)-set(test))
    shuffled=development.copy();random.Random(seed+1).shuffle(shuffled)
    folds=[sorted(shuffled[i::3]) for i in range(3)]
    return dict(test=test,development=development,validation_folds=folds,seed=seed)


def validate_mri(image):
    image=np.asarray(image)
    if image.ndim!=3 or image.shape[-1]!=3 or min(image.shape[:2])<32 or max(image.shape[:2])>2048:
        raise ValueError('Expected a single 32–2048 pixel H×W×3 registered MRI slice')
    if not np.issubdtype(image.dtype,np.number) or not np.isfinite(image).all() or image.min()<0:
        raise ValueError('Expected finite nonnegative numeric MRI intensities')
    if any(float(np.ptp(image[...,c].astype(np.float32)))<=1e-6 for c in range(3)):
        raise ValueError('One or more MRI channels have no usable intensity variation')
    return image


def summarize(rows):
    patients=sorted({r['patient_id'] for r in rows})
    patient_dice=[np.mean([r['dice'] for r in rows if r['patient_id']==p]) for p in patients]
    positive=[r for r in rows if r['reference_pixels']>0];negative=[r for r in rows if r['reference_pixels']==0]
    rng=np.random.default_rng(20261130)
    bootstrap=[np.mean(rng.choice(patient_dice,len(patient_dice),replace=True)) for _ in range(2000)]
    return dict(patients=len(patients),slices=len(rows),mean_slice_dice=float(np.mean([r['dice'] for r in rows])),
        mean_slice_iou=float(np.mean([r['iou'] for r in rows])),mean_patient_dice=float(np.mean(patient_dice)),
        patient_bootstrap_95_interval=np.percentile(bootstrap,[2.5,97.5]).tolist(),
        positive_slice_dice=float(np.mean([r['dice'] for r in positive])) if positive else None,
        positive_slice_iou=float(np.mean([r['iou'] for r in positive])) if positive else None,
        negative_slices=len(negative),negative_slices_with_false_positives=sum(r['predicted_pixels']>0 for r in negative),
        negative_slice_false_positive_rate=sum(r['predicted_pixels']>0 for r in negative)/len(negative) if negative else None,
        false_positive_pixels=sum(r['fp'] for r in rows),false_negative_pixels=sum(r['fn'] for r in rows))
