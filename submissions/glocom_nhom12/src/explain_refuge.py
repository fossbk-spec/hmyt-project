"""Input-gradient saliency for an already authenticated M4 model, not a clinical explanation.

Use the original held-out fold model and the original normalized 384px tensor.
No data loading, no training, no pretrained weights, no test access in this module.
The caller must supply the exact model and authorized development input. This
does not support F0 weights (different preprocessing/model lineage).
"""
import numpy as np


def saliency(model, x, archived_probability, *, tolerance=1e-4):
    """Return map and reconstructed 4-view probability; abort if score replay fails.

    x: [1,3,384,384] float tensor after original RGB bicubic + LAB CLAHE +
    ImageNet normalization. model: original held-out EMA already strict-loaded.
    Gradients are through the full four-view probability average, not a
    single backbone or a replacement model. Output is on the model input grid.
    """
    import torch
    if tuple(x.shape) != (1, 3, 384, 384) or not torch.isfinite(x).all():
        raise ValueError("Expected one finite original model input tensor")
    if not (0 <= archived_probability <= 1) or tolerance != 1e-4:
        raise ValueError("Invalid archived score or unapproved replay tolerance")
    model.eval()
    if x.dtype != torch.float32:
        raise ValueError("Require FP32 model input for gradient computation")
    with torch.enable_grad():
        x = x.detach().clone().requires_grad_(True)
        views = (x, x.flip(3), x.flip(2), x.flip((2, 3)))
        score = torch.stack([torch.sigmoid(model(v).float().reshape(())) for v in views]).mean()
        actual = float(score.detach().cpu())
        if not np.isfinite(actual) or abs(actual - archived_probability) > tolerance:
            raise ValueError(f"OOF probability replay failed: absolute error {abs(actual-archived_probability):.8g}")
        gradient, = torch.autograd.grad(score, x)
    heat = gradient.abs().amax(dim=1).squeeze(0).detach().cpu().numpy()
    if not np.isfinite(heat).all():
        raise ValueError("Nonfinite attribution")
    scale = float(heat.max())
    if scale <= 0:
        raise ValueError("No nonzero attribution; report as inconclusive")
    return heat / scale, actual
