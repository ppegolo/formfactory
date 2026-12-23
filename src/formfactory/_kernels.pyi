import numpy as np

def local_density(
    points: np.ndarray,
    centres: np.ndarray,
    ell: np.ndarray,
    exps: np.ndarray,
    ctr: np.ndarray,
    poly: np.ndarray,
) -> np.ndarray: ...
def free_atom_total_own(
    points: np.ndarray, centres: np.ndarray, radii: np.ndarray, table: np.ndarray, row: np.ndarray
) -> np.ndarray: ...
