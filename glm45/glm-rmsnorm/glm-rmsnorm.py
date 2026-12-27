import torch

def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns a float64 tensor with the same shape as x.
    """
    x_f64 = x.to(dtype=torch.float64)
    gamma_f64 = gamma.to(dtype=torch.float64)

    mean_sq = x_f64.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + eps)
    return x_f64 * inv_rms * gamma_f64