"""Muon (Jordan et al. 2024) con la escala de Moonlight (arXiv 2502.16982) y weight decay desacoplado.

Con la escala 0,2·sqrt(max(filas, columnas)) el RMS de la actualización se parece al de AdamW, así que
Muon y AdamW pueden compartir learning rate y weight decay.
"""
import torch


@torch.no_grad()
def newton_schulz(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        m = x @ x.mT
        x = a * x + (b * m + c * m @ m) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    """Para matrices 2D. Si un parámetro tiene el atributo `muon_split = k`, se trata como k matrices apiladas."""

    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.1, nesterov=True, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov,
                                      ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"].mul_(mu).add_(p.grad)
                g = p.grad.add(buf, alpha=mu) if group["nesterov"] else buf
                k = getattr(p, "muon_split", 1)
                g = g.view(k, -1, g.size(-1))
                u = newton_schulz(g, group["ns_steps"]) * (0.2 * max(g.size(-2), g.size(-1)) ** 0.5)
                p.mul_(1 - lr * wd).add_(u.view_as(p).to(p.dtype), alpha=-lr)
