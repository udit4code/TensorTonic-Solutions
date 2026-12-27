import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Step 1 : Convert g to a numpy array
    arr = np.asarray(g, dtype=np.float64)
    # Step 2 : Compute l2 norm
    # norm = np.linalg.norm(arr, 2)
    norm = np.sqrt(np.sum(arr * arr))

    # Step 3 : Compute clipping 
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        return arr * scale

    return arr.copy()