"""Stage 1: train 6 PDEs x 3 seeds PINNs (Adam -> L-BFGS), save model + all-layer activations."""
import sys, time, copy
import numpy as np, torch
from common import *


def sample(pde, n, g):
    x0, x1 = SPEC[pde]["x"]
    x = torch.rand(n, 1, generator=g) * (x1 - x0) + x0
    t = torch.rand(n, 1, generator=g)
    return x.to(DEV), t.to(DEV)


def make_batch(pde, g):
    xf, tf = sample(pde, CFG["n_f"], g)
    xi, _ = sample(pde, CFG["n_ic"], g)
    _, tb = sample(pde, CFG["n_bc"], g)
    return xf, tf, xi, tb


def losses(pde, net, batch):
    xf, tf, xi, tb = batch
    x0, x1 = SPEC[pde]["x"]
    lf = (residual(pde, net, xf.clone(), tf.clone()) ** 2).sum(1).mean()
    li = ((net(xi, torch.zeros_like(xi)) - ic(pde, xi)) ** 2).sum(1).mean()
    xa, xb = torch.full_like(tb, x0), torch.full_like(tb, x1)
    if SPEC[pde]["bc"] == "dirichlet":
        lb = (((net(xa, tb) - dirichlet_g(pde, xa, tb)) ** 2).sum(1).mean()
              + ((net(xb, tb) - dirichlet_g(pde, xb, tb)) ** 2).sum(1).mean())
    else:
        xa.requires_grad_(True); xb.requires_grad_(True)
        ua, ub = net(xa, tb), net(xb, tb)
        dua = torch.cat([torch.autograd.grad(ua[:, i].sum(), xa, create_graph=True)[0] for i in range(ua.shape[1])], 1)
        dub = torch.cat([torch.autograd.grad(ub[:, i].sum(), xb, create_graph=True)[0] for i in range(ub.shape[1])], 1)
        lb = ((ua - ub) ** 2).sum(1).mean() + ((dua - dub) ** 2).sum(1).mean()
    tot = CFG["w_bc"] * lb + CFG["w_ic"] * li + CFG["w_f"] * lf
    return tot, lf, li, lb


def train(pde, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    net = MLP(SPEC[pde]["dout"], CFG["width"], CFG["layers"]).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["adam_lr"])
    for it in range(CFG["adam_iters"]):
        tot, *_ = losses(pde, net, make_batch(pde, g))
        opt.zero_grad(set_to_none=True); tot.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["clip"]); opt.step()
    batch = make_batch(pde, g)
    adam_loss = losses(pde, net, batch)[0].item()
    backup = copy.deepcopy(net.state_dict())
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=CFG["lbfgs_iters"],
                           history_size=50, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(set_to_none=True)
        l = losses(pde, net, batch)[0]; l.backward(); return l
    try:
        lb.step(closure)
        lbfgs_loss = losses(pde, net, batch)[0].item()
        if not np.isfinite(lbfgs_loss) or lbfgs_loss > adam_loss:
            net.load_state_dict(backup); lbfgs_loss = float("nan")
    except Exception:
        net.load_state_dict(backup); lbfgs_loss = float("nan")
    return net, adam_loss, lbfgs_loss


@torch.no_grad()
def grid_eval(pde, net):
    xg, tg = grid(pde)
    X, T = np.meshgrid(xg, tg, indexing="ij")
    x = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=DEV)
    t = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=DEV)
    y, hs = net(x, t, return_hidden=True)
    return y.cpu().numpy(), [h.cpu().numpy() for h in hs]


def main():
    todo = [(p, s) for p in PDES for s in PINN_SEEDS]
    for pde, seed in todo:
        tag = f"{pde}_s{seed}"
        res_path = os.path.join(DIRS["results"], f"pinn_{tag}.json")
        if os.path.exists(res_path):
            r = jload(res_path)
            print(f"  [cached] {tag:16s} L2={r['l2']:.4f} res={r['res_loss']:.2e}")
            continue
        t0 = time.time()
        net, la, ll = train(pde, seed)
        y, hs = grid_eval(pde, net)
        U = reference(pde).reshape(y.shape[0], -1)
        l2 = float(np.linalg.norm(y - U) / np.linalg.norm(U))
        g = torch.Generator().manual_seed(99)
        res_loss = float((residual(pde, net, *[a.clone() for a in sample(pde, 4000, g)]) ** 2).sum(1).mean().item())
        torch.save(net.state_dict(), os.path.join(DIRS["pinns"], f"{tag}.pt"))
        np.savez(os.path.join(DIRS["acts"], f"{tag}.npz"), y=y.astype(np.float32),
                 W_out=net.out.weight.detach().cpu().numpy(), b_out=net.out.bias.detach().cpu().numpy(),
                 **{f"h{i+1}": h.astype(np.float32) for i, h in enumerate(hs)})
        r = dict(pde=pde, seed=seed, l2=l2, res_loss=res_loss, adam_loss=la, lbfgs_loss=ll,
                 lbfgs_used=bool(np.isfinite(ll)), secs=time.time() - t0)
        jdump(r, res_path)
        print(f"  {tag:16s} L2={l2:.4f} res={res_loss:.2e} adam={la:.2e} lbfgs={ll:.2e} ({r['secs']:.0f}s)", flush=True)


if __name__ == "__main__":
    print(f"== stage 1: PINN training on {DEV} ==")
    main()
