import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    # Step 0 : Convert fpr and tpr to numpy tensors
    fpr = np.asarray(fpr, dtype=np.float64)
    tpr = np.asarray(tpr, dtype=np.float64)
    # Step 1 : Compute height averages
    # Eg : tpr = [0, 1, 1], n = 3
    # Now, tpr[:-1] = [0, 1] and tpr[1:] = [1, 1]
    # So, we need n - 1 = 3 - 1 = 2 heights/
    # height[0] = 0.5*(tpr[0] + tpr[1]) = 0.5 * (0 + 1) = 0.5
    # height[1] = 0.5*(tpr[1] + tpr[2]) = 0.5 * (1 + 1) = 1
    heights = 0.5*(tpr[:-1] + tpr[1:])
    # Step 2 : Compute widths
    widths = (fpr[1:] - fpr[:-1])
    # Step 3 : Compute area 
    area = np.sum(widths * heights)
    return float(area) 