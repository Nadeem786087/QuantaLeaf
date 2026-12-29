"""Grad-CAM and interventional linear SHAP for the same predicted logit."""

import torch

from .models import transform


def export(prep, clf, a):
    z, p, m = prep
    return dict(
        mean=z.mean_,
        scale=z.scale_,
        center=p.mean_,
        components=p.components_,
        slope=m.scale_,
        offset=m.min_,
        coef=clf.coef_,
        intercept=clf.intercept_,
        background=a.mean(0),
        labels=clf.classes_,
    )


def explain(net, image, params):
    with torch.inference_mode(False), torch.enable_grad():
        x = transform(image)[None]
        f = net(x).detach().requires_grad_(True)
        tensor = lambda key: torch.as_tensor(params[key], dtype=torch.float64)
        z = (f.mean((2, 3)).double() - tensor("mean")) / tensor("scale")
        pcs = ((z - tensor("center")) @ tensor("components").T) * tensor(
            "slope"
        ) + tensor("offset")
        logits = (pcs @ tensor("coef").T + tensor("intercept"))[0]
        i = int(logits.argmax())
        g = torch.autograd.grad(logits[i], f)[0]
        cam = (g.mean((2, 3), keepdim=True) * f).sum(1).relu()[0]
        cam = cam / (cam.max() + 1e-12)
        phi = (pcs[0] - tensor("background")) * tensor("coef")[i]
        base = tensor("background") @ tensor("coef")[i] + tensor("intercept")[i]
        if not torch.allclose(base + phi.sum(), logits[i]):
            raise ValueError("Additivity failed")
        return dict(
            probs=logits.softmax(0).detach().numpy(),
            cam=cam.detach().numpy(),
            phi=phi.detach().numpy(),
            base=float(base),
            logit=logits[i].item(),
        )
