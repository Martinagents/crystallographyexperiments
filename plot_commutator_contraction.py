"""
Visualization of iterated commutator contraction in E(n).

Plots:
1. Convergence traces for different ||A-I||_F thresholds
2. Phase diagram: does every trial converge as a function of ||A-I||_F?
3. Per-step contraction ratios: is c_{k+1}/c_k < 1 at EVERY step?
"""

import numpy as np
from scipy.linalg import expm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── E(n) arithmetic ──

def multiply(g, h):
    A, a = g; B, b = h
    return (A @ B, A @ b + a)

def inverse(g):
    A, a = g; At = A.T
    return (At, -At @ a)

def commutator(g, h):
    return multiply(multiply(g, h), multiply(inverse(g), inverse(h)))

def rot_dist(g):
    return np.linalg.norm(g[0] - np.eye(g[0].shape[0]))

def trans_norm(g):
    return np.linalg.norm(g[1])

def element_norm(g):
    """Combined norm ||(A,a)|| = ||A-I||_F + ||a||"""
    return rot_dist(g) + trans_norm(g)

def sample_rotation(n, eps, rng):
    S = rng.standard_normal((n, n))
    S = (S - S.T) / 2
    S *= eps / (np.linalg.norm(S) * np.sqrt(2) + 1e-30)
    A = expm(S)
    U, _, Vt = np.linalg.svd(A)
    return U @ Vt

def sample_element(n, rot_eps, trans_scale, rng):
    A = sample_rotation(n, rot_eps, rng)
    a = rng.standard_normal(n)
    a *= trans_scale / (np.linalg.norm(a) + 1e-30)
    return (A, a)

def run_trial(n, g, h, num_iters):
    """Returns arrays: rot_dist, trans_norm, element_norm, per-step ratios."""
    rd = np.zeros(num_iters + 1)
    tn = np.zeros(num_iters + 1)
    en = np.zeros(num_iters + 1)

    c = commutator(g, h)
    rd[0] = rot_dist(c)
    tn[0] = trans_norm(c)
    en[0] = element_norm(c)

    for k in range(1, num_iters + 1):
        c = commutator(g, c)  # Scheme 1
        rd[k] = rot_dist(c)
        tn[k] = trans_norm(c)
        en[k] = element_norm(c)

    return rd, tn, en


# ── Main ──

rng = np.random.default_rng(123)
n = 6
num_iters = 30
num_trials = 10

# Fine grid of eps values to find the threshold
eps_values = np.concatenate([
    np.linspace(0.01, 0.5, 20),
    np.linspace(0.5, 1.0, 15),
    np.linspace(1.0, 1.6, 10),
])
eps_values = np.sort(np.unique(eps_values))

fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle(f'Iterated Commutator Contraction in E({n})\n'
             f'Scheme: $c_{{k+1}} = [g, c_k]$,  {num_trials} random trials per $\\varepsilon$',
             fontsize=14, fontweight='bold')

# ════════════════════════════════════════════════════════════════════════════
# Panel (a): Convergence traces for selected eps values
# ════════════════════════════════════════════════════════════════════════════
ax = axes[0, 0]
ax.set_title('(a) Element norm $\\|c_k\\|$ vs iteration', fontsize=12)

selected_eps = [0.05, 0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.4]
cmap = plt.cm.coolwarm
colors_sel = [cmap(i / (len(selected_eps) - 1)) for i in range(len(selected_eps))]

for ie, eps in enumerate(selected_eps):
    for trial in range(num_trials):
        g = sample_element(n, eps, 1.0, rng)
        h = sample_element(n, eps, 1.0, rng)
        rd, tn, en = run_trial(n, g, h, num_iters)
        alpha = 0.15 if num_trials > 3 else 0.5
        lw = 0.8
        label = f'$\\varepsilon={eps}$' if trial == 0 else None
        ax.semilogy(range(num_iters + 1), en, color=colors_sel[ie],
                    alpha=alpha, lw=lw, label=label)

ax.set_xlabel('Iteration $k$')
ax.set_ylabel('$\\|R(c_k)-I\\|_F + \\|t(c_k)\\|$')
ax.set_ylim(1e-16, 1e2)
ax.axhline(1e-13, color='gray', ls=':', lw=0.8, label='float64 floor')
ax.legend(fontsize=8, loc='upper right', ncol=2)
ax.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════════════════════════════
# Panel (b): Phase diagram — convergence vs eps
# ════════════════════════════════════════════════════════════════════════════
ax = axes[0, 1]
ax.set_title('(b) Convergence vs $\\|A-I\\|_F$ threshold', fontsize=12)

num_phase_trials = 30
converged_frac = []
min_norms_mean = []
min_norms_all = []

for eps in eps_values:
    n_conv = 0
    mins = []
    for trial in range(num_phase_trials):
        g = sample_element(n, eps, 1.0, rng)
        h = sample_element(n, eps, 1.0, rng)
        rd, tn, en = run_trial(n, g, h, num_iters)
        mn = np.min(en)
        mins.append(mn)
        if mn < 1e-8:
            n_conv += 1
    converged_frac.append(n_conv / num_phase_trials)
    min_norms_mean.append(np.median(mins))
    min_norms_all.append(mins)

ax2 = ax.twinx()
ax.plot(eps_values, converged_frac, 'b-o', ms=4, lw=2, label='Fraction converged')
ax.set_ylabel('Fraction converged (min norm < $10^{-8}$)', color='b')
ax.set_xlabel('$\\varepsilon = \\|A-I\\|_F$ target')
ax.tick_params(axis='y', colors='b')
ax.set_ylim(-0.05, 1.05)
ax.axhline(1.0, color='b', ls=':', alpha=0.3)
ax.axhline(0.0, color='b', ls=':', alpha=0.3)

ax2.semilogy(eps_values, min_norms_mean, 'r-s', ms=3, lw=1.5, label='Median min norm')
ax2.set_ylabel('Median min $\\|c_k\\|$ achieved', color='r')
ax2.tick_params(axis='y', colors='r')
ax2.set_ylim(1e-16, 1e2)

# scatter all trials faintly
for i, eps in enumerate(eps_values):
    ax2.scatter([eps]*len(min_norms_all[i]), min_norms_all[i],
                c='r', alpha=0.08, s=8, zorder=1)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='center right')
ax.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════════════════════════════
# Panel (c): Per-step contraction ratio  r_k = ||c_{k+1}|| / ||c_k||
# ════════════════════════════════════════════════════════════════════════════
ax = axes[1, 0]
ax.set_title('(c) Per-step contraction ratio $\\|c_{k+1}\\|/\\|c_k\\|$', fontsize=12)

check_eps = [0.05, 0.1, 0.3, 0.5, 0.8, 1.2]
colors_chk = [cmap(i / (len(check_eps) - 1)) for i in range(len(check_eps))]

for ie, eps in enumerate(check_eps):
    for trial in range(8):
        g = sample_element(n, eps, 1.0, rng)
        h = sample_element(n, eps, 1.0, rng)
        rd, tn, en = run_trial(n, g, h, num_iters)
        # ratio of successive element norms
        ratios = en[1:] / np.maximum(en[:-1], 1e-300)
        label = f'$\\varepsilon={eps}$' if trial == 0 else None
        ax.semilogy(range(len(ratios)), ratios, color=colors_chk[ie],
                    alpha=0.25, lw=0.8, label=label)

ax.axhline(1.0, color='black', ls='-', lw=1.5, label='$r_k = 1$ (no contraction)')
ax.set_xlabel('Step $k$')
ax.set_ylabel('$r_k = \\|c_{k+1}\\| / \\|c_k\\|$')
ax.set_ylim(1e-4, 1e4)
ax.legend(fontsize=8, loc='upper left', ncol=2)
ax.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════════════════════════════
# Panel (d): Convergence across dimensions
# ════════════════════════════════════════════════════════════════════════════
ax = axes[1, 1]
ax.set_title('(d) Convergence across dimensions (eps=0.3)', fontsize=12)

dims_to_test = [3, 5, 6, 11, 20]
colors_dim = plt.cm.viridis(np.linspace(0.1, 0.9, len(dims_to_test)))

for id, dim in enumerate(dims_to_test):
    for trial in range(6):
        g = sample_element(dim, 0.3, 1.0, rng)
        h = sample_element(dim, 0.3, 1.0, rng)
        rd, tn, en = run_trial(dim, g, h, num_iters)
        label = f'$n={dim}$' if trial == 0 else None
        ax.semilogy(range(num_iters + 1), en, color=colors_dim[id],
                    alpha=0.3, lw=0.8, label=label)

ax.set_xlabel('Iteration $k$')
ax.set_ylabel('$\\|R(c_k)-I\\|_F + \\|t(c_k)\\|$')
ax.set_ylim(1e-16, 1e2)
ax.axhline(1e-13, color='gray', ls=':', lw=0.8)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/user/crystallographyexperiments/commutator_contraction.png', dpi=150)
print("Saved commutator_contraction.png")
