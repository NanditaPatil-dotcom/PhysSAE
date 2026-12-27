"""Unit tests. Pipeline aborts if any FAIL."""
import sys, time
import numpy as np, torch
from common import *

fails = []
def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        fails.append(name)

print("== unit tests ==")
rng = np.random.default_rng(0)

# 1. ESF definitions
check("ESF uniform field ~0.80", abs(esf(np.ones(4000)) - 0.8) < 1e-3, f"({esf(np.ones(4000)):.4f})")
spike = np.zeros(4000); spike[7] = 1.0
check("ESF single spike = 1/N", esf(spike) == 1 / 4000, f"({esf(spike):.5f})")
e1 = rng.exponential(size=4000); e2 = np.abs(rng.standard_normal(4000)) ** 8
check("ESF cumulative differs by distribution", esf(e2) < esf(e1) - 0.2, f"(exp {esf(e1):.3f}, heavy {esf(e2):.3f})")
lit = [esf_paper_literal(e) for e in (e1, e2, np.ones(4000) + rng.random(4000))]
check("paper Eq.21 literal is ~0.80 for ANY field (bug confirmed)", all(abs(l - 0.8) < 0.01 for l in lit),
      "(" + ", ".join(f"{l:.3f}" for l in lit) + ")")

# 2. correlation / regression helpers
a, b = rng.standard_normal(500), rng.standard_normal(500)
check("pearson == np.corrcoef", abs(pearson(a, b) - np.corrcoef(a, b)[0, 1]) < 1e-12)
y = a + 0.3 * b
r1, r2 = r2_ols(y, a), r2_ols(y, a, rng.standard_normal(500))
check("nested OLS R2 never decreases", r2 >= r1 - 1e-12, f"({r1:.4f} -> {r2:.4f})")

# 3. residuals on analytic solutions (autograd path)
def resid_max(pde, f, n=2000):
    x0, x1 = SPEC[pde]["x"]
    x = torch.rand(n, 1, dtype=torch.float64) * (x1 - x0) + x0
    t = torch.rand(n, 1, dtype=torch.float64)
    return residual(pde, f, x, t).abs().max().item()
check("heat exact solves heat residual", resid_max("heat", lambda x, t: heat_exact(x, t, torch)) < 1e-10)
for p in ["conv_easy", "conv_hard"]:
    bta = SPEC[p]["beta"]
    check(f"{p} exact solves residual", resid_max(p, lambda x, t: torch.sin(math.pi * (x - bta * t))) < 1e-9)
check("NLS soliton solves residual",
      resid_max("schrodinger", lambda x, t: torch.cat(soliton_exact(x, t, torch), 1)) < 1e-9)
check("heat IC/BC consistent with exact",
      abs(heat_exact(np.array(0.3), np.array(0.0)) - np.exp(-5 * 0.09)) < 1e-12)

# 4. spectral references: self-convergence
t0 = time.time()
for p, (n1, n2), tol in [("burgers", (2048, 4096), 2e-2), ("allen_cahn", (1024, 2048), 1e-2)]:
    if QUICK:
        n1, n2 = n1 // 4, n2 // 4; tol = 1.0
    U1, U2 = reference(p, use_cache=False, N=n1), reference(p, use_cache=False, N=n2)
    d = np.abs(U1 - U2).max(); rel = np.linalg.norm(U1 - U2) / np.linalg.norm(U2)
    check(f"{p} reference self-convergence N={n1} vs {n2}", rel < tol, f"(rel L2 {rel:.2e}, max {d:.2e})")
xg, tg = grid("burgers")
Ub = reference("burgers")
check("burgers ref matches IC at t=0", np.abs(Ub[:, 0] + np.sin(np.pi * xg)).max() < 1e-6)
check("burgers ref stays odd/bounded", np.abs(Ub).max() <= 1.0 + 1e-3, f"(max|u| {np.abs(Ub).max():.4f})")
for p in PDES:
    reference(p)  # cache all
print(f"  (references built/cached in {time.time()-t0:.1f}s)")

# 5. intervention identity: explicit forward through readout == closed form, linear in alpha
torch.manual_seed(0)
net = MLP(2).double()
x = torch.rand(300, 1, dtype=torch.float64); t = torch.rand(300, 1, dtype=torch.float64)
with torch.no_grad():
    y, hs = net(x, t, return_hidden=True)
H = hs[-1].numpy(); mu, sd = H.mean(0), H.std(0) + 1e-6
sae = SAE(128, 64).double()
Z = sae.encode(torch.as_tensor((H - mu) / sd)).detach().numpy()
k = int(np.argmax(Z.std(0))); dk = sae.W_dec[:, k].detach().numpy()
Wout = net.out.weight.detach().numpy()
errs = []
for al in CFG["alphas"]:
    Hcf = H - al * Z[:, [k]] * (sd * dk)[None, :]              # corrected: un-normalised direction
    with torch.no_grad():
        du = (net.out(torch.as_tensor(H)) - net.out(torch.as_tensor(Hcf))).numpy()
    errs.append(np.abs(np.linalg.norm(du, axis=1) - delta_u_mag(Z[:, k], sd * dk, Wout, al)).max())
check("du forward == alpha*z_k*W_out(sigma*d_k)", max(errs) < 1e-10, f"(max err {max(errs):.1e})")
m1 = delta_u_mag(Z[:, k], sd * dk, Wout, 1.0)
check("|du| proportional to z_k (so ESF(du)==ESF(z_k))", abs(esf(m1) - esf(Z[:, k])) < 1e-12,
      f"(corr {pearson(m1, Z[:, k]):.6f})")

# 6. SAE projection keeps unit-norm columns
s2 = SAE(16, 32); s2.W_dec.data *= 3; s2.project()
check("decoder unit norm after projection", torch.allclose(s2.W_dec.norm(dim=0), torch.ones(32)))

print(f"== {'ALL TESTS PASSED' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)} ==")
sys.exit(1 if fails else 0)
