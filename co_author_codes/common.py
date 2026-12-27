"""PhysSAE Phase 1 -- shared config, PDEs, reference solutions, models, metrics.
Every number the pipeline reports is computed from functions in this file."""
import os, json, time, math
import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------- config
ROOT = os.environ.get("PHYSAE_ROOT", "/data4/icmr/physae")
QUICK = os.environ.get("PHYSAE_QUICK", "0") == "1"   # tiny smoke-test mode
DIRS = {k: os.path.join(ROOT, k) for k in ["refs", "pinns", "acts", "results", "logs"]}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

PDES = ["heat", "burgers", "allen_cahn", "conv_easy", "conv_hard", "schrodinger"]
PINN_SEEDS = [0, 1, 2]
SAE_SEEDS = [0, 1, 2]

CFG = dict(
    layers=5, width=128,
    adam_iters=200 if QUICK else 8000, adam_lr=1e-3, clip=1.0,
    lbfgs_iters=10 if QUICK else 300,
    n_f=3000, n_ic=150, n_bc=150, w_bc=100.0, w_ic=100.0, w_f=1.0,
    nx=200, nt=100,
    D=512, lam=2e-2, sae_epochs=20 if QUICK else 600, sae_batch=8192, sae_lr=1e-3,
    eval_frac=0.2, n_perm=50 if QUICK else 500, n_ctrl=10, n_rand_pairs=20,
    alphas=[0.25, 0.5, 1.0, 1.5], esf_delta=0.80,
)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("PHYSAE_THREADS", "4")))

# Paper (v2) values, printed beside ours for comparison only.
PAPER = {
    "l2":   dict(heat=0.025, burgers=0.207, allen_cahn=0.930, conv_easy=0.266, conv_hard=0.951, schrodinger=0.119),
    "sae":  dict(heat=0.165, burgers=0.374, allen_cahn=0.476, conv_easy=0.366, conv_hard=0.373, schrodinger=0.179),
    "pca":  dict(heat=0.700, burgers=0.585, allen_cahn=0.576, conv_easy=0.546, conv_hard=0.745, schrodinger=0.406),
    "ica":  dict(heat=0.587, burgers=0.574, allen_cahn=0.622, conv_easy=0.571, conv_hard=0.653, schrodinger=0.538),
    "sd":   dict(heat=0.278, burgers=0.341, allen_cahn=0.412, conv_easy=0.423, conv_hard=0.292, schrodinger=0.312),
    "maxr": dict(heat=0.890, burgers=0.804, allen_cahn=0.692, conv_easy=0.872, conv_hard=0.951, schrodinger=0.920),
    "negc": dict(heat=-0.025, burgers=0.005, allen_cahn=0.043, conv_easy=0.049, conv_hard=0.125, schrodinger=-0.013),
    "bil":  dict(heat=0.053, burgers=0.097, allen_cahn=0.088, conv_easy=0.146, conv_hard=0.030, schrodinger=0.102),
    "cos":  dict(heat=0.364, burgers=0.371, allen_cahn=0.364, conv_easy=0.353, conv_hard=0.331, schrodinger=0.336),
}

# ----------------------------------------------------------------- PDE specs
NU_B = 0.01 / math.pi
SOL_A, SOL_V = 2.0, 2.0  # NLS soliton amplitude / velocity (paper does not state them)

SPEC = {
    "heat":        dict(x=(-1.0, 1.0), dout=1, bc="dirichlet"),
    "burgers":     dict(x=(-1.0, 1.0), dout=1, bc="dirichlet"),
    "allen_cahn":  dict(x=(-1.0, 1.0), dout=1, bc="periodic"),
    "conv_easy":   dict(x=(-1.0, 1.0), dout=1, bc="periodic", beta=1.0),
    "conv_hard":   dict(x=(-1.0, 1.0), dout=1, bc="periodic", beta=30.0),
    "schrodinger": dict(x=(-5.0, 5.0), dout=2, bc="periodic"),
}


def heat_exact(x, t, lib=np):
    s = 1.0 + 20.0 * t
    return lib.exp(-5.0 * x ** 2 / s) / lib.sqrt(s)


def soliton_exact(x, t, lib=np):
    xi = x - SOL_V * t
    amp = SOL_A / lib.cosh(SOL_A * xi)
    th = SOL_V * x + 0.5 * (SOL_A ** 2 - SOL_V ** 2) * t
    return amp * lib.cos(th), amp * lib.sin(th)


def ic(pde, x, lib=torch):
    if pde == "heat":
        return lib.exp(-5.0 * x ** 2)
    if pde == "burgers":
        return -lib.sin(math.pi * x)
    if pde == "allen_cahn":
        return x ** 2 * lib.cos(math.pi * x)
    if pde.startswith("conv"):
        return lib.sin(math.pi * x)
    if pde == "schrodinger":
        u, v = soliton_exact(x, 0.0 * x, lib)
        return lib.cat([u, v], 1) if lib is torch else np.stack([u, v], -1)
    raise ValueError(pde)


def dirichlet_g(pde, x, t):
    if pde == "heat":
        return heat_exact(x, t, torch)
    return torch.zeros_like(x)


def _g(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def residual(pde, f, x, t):
    """PDE residual (N x n_eq). f(x,t)->(N x dout). x,t: (N x 1) tensors."""
    x = x.requires_grad_(True); t = t.requires_grad_(True)
    out = f(x, t)
    if pde == "schrodinger":
        u, v = out[:, :1], out[:, 1:2]
        ut, vt = _g(u, t), _g(v, t)
        uxx, vxx = _g(_g(u, x), x), _g(_g(v, x), x)
        m = u ** 2 + v ** 2
        return torch.cat([-vt + 0.5 * uxx + m * u, ut + 0.5 * vxx + m * v], 1)
    u = out
    ut, ux = _g(u, t), _g(u, x)
    if pde == "heat":
        return ut - _g(ux, x)
    if pde == "burgers":
        return ut + u * ux - NU_B * _g(ux, x)
    if pde == "allen_cahn":
        return ut - 1e-4 * _g(ux, x) - 5.0 * u + 5.0 * u ** 3
    if pde.startswith("conv"):
        return ut + SPEC[pde]["beta"] * ux
    raise ValueError(pde)


# ----------------------------------------------------------------- reference solutions
def grid(pde):
    x0, x1 = SPEC[pde]["x"]
    return np.linspace(x0, x1, CFG["nx"]), np.linspace(0.0, 1.0, CFG["nt"])


def _spectral_periodic(pde, N, m_sub=100):
    """Lawson (integrating-factor) RK4, periodic on [-1,1). Returns u on (nx, nt) eval grid."""
    xs = -1.0 + 2.0 * np.arange(N) / N
    k = np.pi * np.fft.rfftfreq(N, 1.0 / N)
    kmax = k.max()
    dealias = (k < (2.0 / 3.0) * kmax).astype(float)
    if pde == "burgers":
        L = -NU_B * k ** 2
        def NL(vh):
            u = np.fft.irfft(vh, N)
            return -0.5j * k * np.fft.rfft(u * u) * dealias
        u0 = -np.sin(np.pi * xs)
    else:  # allen_cahn
        L = -1e-4 * k ** 2
        def NL(vh):
            u = np.fft.irfft(vh, N)
            return np.fft.rfft(5.0 * u - 5.0 * u ** 3) * dealias
        u0 = xs ** 2 * np.cos(np.pi * xs)
    xg, tg = grid(pde)
    dt = (tg[1] - tg[0]) / m_sub
    E, E2 = np.exp(L * dt), np.exp(L * dt / 2)
    vh = np.fft.rfft(u0)
    snaps = [np.fft.irfft(vh, N)]
    for _ in range(len(tg) - 1):
        for _ in range(m_sub):
            k1 = NL(vh)
            k2 = NL(E2 * (vh + 0.5 * dt * k1))
            k3 = NL(E2 * vh + 0.5 * dt * k2)
            k4 = NL(E * vh + dt * E2 * k3)
            vh = E * vh + dt / 6.0 * (E * k1 + 2.0 * E2 * (k2 + k3) + k4)
        snaps.append(np.fft.irfft(vh, N))
    S = np.stack(snaps, 1)                       # (N, nt)
    xe = np.concatenate([xs, [1.0]]); Se = np.concatenate([S, S[:1]], 0)
    return np.stack([np.interp(xg, xe, Se[:, j]) for j in range(S.shape[1])], 1)


def reference(pde, use_cache=True, N=None):
    """Reference solution on the (nx, nt) eval grid; (nx,nt) or (nx,nt,2) for Schrodinger."""
    path = os.path.join(DIRS["refs"], f"{pde}.npy")
    if use_cache and N is None and os.path.exists(path):
        return np.load(path)
    xg, tg = grid(pde)
    X, T = np.meshgrid(xg, tg, indexing="ij")
    if pde == "heat":
        U = heat_exact(X, T)
    elif pde.startswith("conv"):
        U = np.sin(np.pi * (X - SPEC[pde]["beta"] * T))
    elif pde == "schrodinger":
        U = np.stack(soliton_exact(X, T), -1)
    else:
        U = _spectral_periodic(pde, N or (4096 if pde == "burgers" else 2048))
    if use_cache and N is None:
        np.save(path, U)
    return U


# ----------------------------------------------------------------- concept fields
LOCAL = {"shock_indicator", "norm_gradient", "interface_indicator", "interface_gradient",
         "gradient", "characteristic", "phase_gradient", "amp_gradient"}


def concepts(pde):
    """Concept panel (Table 1 of the paper), from the reference only. Returns dict name->(nx*nt,)"""
    xg, tg = grid(pde)
    X, T = np.meshgrid(xg, tg, indexing="ij")
    U = reference(pde)
    dx = lambda F: np.gradient(F, xg, axis=0)
    dt = lambda F: np.gradient(F, tg, axis=1)
    C = {}
    if pde == "schrodinger":
        u, v = U[..., 0], U[..., 1]
        A = np.sqrt(u ** 2 + v ** 2)
        C["amplitude"] = A; C["real"] = u; C["imag"] = v
        C["phase_gradient"] = np.abs((u * dx(v) - v * dx(u)) / (A ** 2 + 1e-12))
        C["amp_gradient"] = np.abs(dx(A)); C["amp_rate"] = np.abs(dt(A)); C["x"] = X
    else:
        u = U; ux = dx(u)
        if pde == "heat":
            C.update(amplitude=np.abs(u), gradient=np.abs(ux), curvature=np.abs(dx(ux)),
                     temporal=np.abs(dt(u)), signed=u)
        elif pde == "burgers":
            C.update(amplitude=np.abs(u), shock_indicator=np.abs(ux) / np.abs(ux).max(),
                     curvature=np.abs(dx(ux)), temporal=np.abs(dt(u)), signed=u, x=X,
                     norm_gradient=np.abs(ux))
        elif pde == "allen_cahn":
            C.update(amplitude=np.abs(u), interface_indicator=np.exp(-u ** 2 / 0.05),
                     interface_gradient=np.abs(ux), reaction=np.abs(u ** 3 - u),
                     temporal=np.abs(dt(u)), signed=u)
        else:
            b = SPEC[pde]["beta"]
            C.update(amplitude=np.abs(u), gradient=np.abs(ux), temporal=np.abs(dt(u)), signed=u,
                     characteristic=X - b * T, x=X, t=T)
    return {k: v.reshape(-1).astype(np.float64) for k, v in C.items()}


def coords(pde):
    xg, tg = grid(pde)
    X, T = np.meshgrid(xg, tg, indexing="ij")
    return X.reshape(-1), T.reshape(-1)


# ----------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, dout, width=128, layers=5):
        super().__init__()
        dims = [2] + [width] * layers
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(width, dout)
        for m in list(self.hidden) + [self.out]:
            nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, t, return_hidden=False):
        h = torch.cat([x, t], 1); hs = []
        for lin in self.hidden:
            h = torch.tanh(lin(h)); hs.append(h)
        y = self.out(h)
        return (y, hs) if return_hidden else y


class SAE(nn.Module):
    """ReLU SAE (relu=True) or linear-encoder sparse dictionary (relu=False). Unit-norm decoder cols."""
    def __init__(self, d, D, relu=True):
        super().__init__()
        Wd = torch.randn(d, D); Wd = Wd / Wd.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(Wd)
        self.W_enc = nn.Parameter(Wd.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(D))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.relu = relu

    def encode(self, h):
        z = h @ self.W_enc.t() + self.b_enc
        return torch.relu(z) if self.relu else z

    def decode(self, z):
        return z @ self.W_dec.t() + self.b_dec

    @torch.no_grad()
    def project(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-12)


def train_sae(Xtr, seed, D=None, lam=None, relu=True, epochs=None):
    """Loss = E||x - xhat||_2^2 (sum over dims) + lam * E||z||_1 (Eq. 15)."""
    D = D or CFG["D"]; lam = CFG["lam"] if lam is None else lam
    epochs = epochs or CFG["sae_epochs"]
    torch.manual_seed(seed)
    sae = SAE(Xtr.shape[1], D, relu).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), lr=CFG["sae_lr"])
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0], generator=g).to(DEV)
        for i in range(0, X.shape[0], CFG["sae_batch"]):
            xb = X[perm[i:i + CFG["sae_batch"]]]
            z = sae.encode(xb)
            loss = ((xb - sae.decode(z)) ** 2).sum(1).mean() + lam * z.abs().sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sae.project()
    return sae


# ----------------------------------------------------------------- metrics
def esf(mag, delta=None):
    """ESF_delta = smallest fraction of points that holds delta of the total |du| mass
    (cumulative-mass definition; what the paper's reported values must have used)."""
    delta = delta or CFG["esf_delta"]
    m = np.sort(np.abs(np.asarray(mag, dtype=np.float64)).ravel())[::-1]
    tot = m.sum()
    if tot <= 0:
        return float("nan")
    k = int(np.searchsorted(np.cumsum(m) / tot, delta - 1e-12)) + 1
    return k / m.size


def esf_paper_literal(mag, delta=None):
    """Eq. 21 as printed: count of points with |du| >= (1-delta)-quantile. ~delta by construction."""
    delta = delta or CFG["esf_delta"]
    m = np.abs(np.asarray(mag)).ravel()
    return float((m >= np.quantile(m, 1 - delta)).mean())


def corr_matrix(Z, C):
    """Pearson r between columns of Z (n x K) and columns of C (n x J). Zero-variance -> 0."""
    Z = Z - Z.mean(0); C = C - C.mean(0)
    zn = np.linalg.norm(Z, axis=0); cn = np.linalg.norm(C, axis=0)
    R = (Z.T @ C) / np.outer(np.where(zn > 0, zn, 1.0), np.where(cn > 0, cn, 1.0))
    R[zn == 0, :] = 0.0; R[:, cn == 0] = 0.0
    return R


def pearson(a, b):
    return float(corr_matrix(np.asarray(a)[:, None], np.asarray(b)[:, None])[0, 0])


def r2_ols(y, *cols):
    X = np.column_stack([np.ones_like(y)] + list(cols))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1.0 - res @ res / ((y - y.mean()) @ (y - y.mean()))


def partial_r(a, b, controls):
    X = np.column_stack([np.ones_like(a)] + list(controls))
    ra = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
    rb = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return pearson(ra, rb)


def delta_u_mag(code, direction_raw, W_out, alpha=1.0):
    """|du| at each point for h_cf = h - alpha*code*direction_raw (direction in RAW hidden space).
    du = alpha*code*(W_out @ direction_raw); returns Euclidean norm over output dims."""
    ro = W_out @ direction_raw                   # (dout,)
    return np.abs(alpha * code) * np.linalg.norm(ro)


def support_capture(mag, concept):
    c = np.abs(concept); mask = c >= np.quantile(c, 0.8)
    return float(mag[mask].sum() / (mag.sum() + 1e-12))


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def jload(path):
    with open(path) as f:
        return json.load(f)
