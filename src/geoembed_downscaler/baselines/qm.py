
import numpy as np

class QuantileMapper:
    """
    Fit per-pixel quantile mapping on coarse series vs targets (1D vectors).
    For simplicity we fit a global mapping on train months then broadcast spatially.
    """
    def __init__(self, n_quant=1001):
        self.nq = n_quant
        self.qs = None
        self.coarse_q = None
        self.target_q = None

    def fit(self, coarse_vals, target_vals):
        # Both are 1D arrays over train times: coarse anomaly and target mean anomaly
        self.qs = np.linspace(0, 1, self.nq)
        self.coarse_q = np.quantile(coarse_vals, self.qs)
        self.target_q = np.quantile(target_vals, self.qs)

    def transform(self, coarse_month):
        # Map each coarse value by quantile interpolation
        if self.qs is None:
            raise RuntimeError("QuantileMapper not fit")
        return np.interp(coarse_month, self.coarse_q, self.target_q)
