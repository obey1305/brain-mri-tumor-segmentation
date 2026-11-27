"""Binary Dice and intersection-over-union with explicit empty-mask convention."""
import numpy as np


def binary_overlap(prediction,target):
    prediction=np.asarray(prediction);target=np.asarray(target)
    if prediction.shape!=target.shape or not prediction.size:
        raise ValueError('Expected matching nonempty masks')
    if not np.isin(prediction,[0,1]).all() or not np.isin(target,[0,1]).all():
        raise ValueError('Expected binary masks, not probabilities')
    p=prediction.astype(bool);t=target.astype(bool)
    intersection=int(np.count_nonzero(p&t))
    total=int(p.sum()+t.sum());union=int(np.count_nonzero(p|t))
    return (2*intersection/total if total else 1.0,intersection/union if union else 1.0)
