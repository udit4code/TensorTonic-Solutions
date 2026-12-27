import torch

def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns a float64 tensor with the same shape as x.
    """
    # Step 1 : Converting both x and gamma to torch.float64 
    # We want to avoid precision loss during squaring, averaging, and scaling (especially when testing reference outputs against low-precision inputs).
    x_f64 = x.to(dtype=torch.float64)
    gamma_f64 = gamma.to(dtype=torch.float64)

    # Step 2 : Last-dimension normalization via dim=-1, keepdim=True so that it matches standard RMSNorm semantics over the feature dimension while broadcasting cleanly across any leading batch/sequence dimensions.
    mean_sq = x_f64.pow(2).mean(dim=-1, keepdim=True)

    # Step 3 : torch.rsqrt(mean_sq + eps) computes $1 / \sqrt{\text{mean}(x^2) + \epsilon}$ in a single fused reciprocal-square-root operation.
    inv_rms = torch.rsqrt(mean_sq + eps)
    return x_f64 * inv_rms * gamma_f64