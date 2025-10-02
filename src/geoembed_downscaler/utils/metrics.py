
import numpy as np

def rmse(y_true, y_pred, mask=None):
    if mask is not None:
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    diff = y_true - y_pred
    return float(np.sqrt(np.mean(diff**2)))

def mae(y_true, y_pred, mask=None):
    if mask is not None:
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    return float(np.mean(np.abs(y_true - y_pred)))

def pearsonr(y_true, y_pred, mask=None, eps=1e-8):
    if mask is not None:
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    x = y_true - y_true.mean()
    y = y_pred - y_pred.mean()
    num = (x*y).sum()
    den = np.sqrt((x*x).sum() * (y*y).sum()) + eps
    return float(num / den)
