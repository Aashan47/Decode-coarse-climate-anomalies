
import numpy as np
from ..data.coarse import resample_to_fine

def broadcast_coarse_to_fine(coarse_arr, coarse_profile, fine_shape, fine_profile, method="nearest"):
    return resample_to_fine(coarse_arr, coarse_profile, fine_shape, fine_profile, method=method)
