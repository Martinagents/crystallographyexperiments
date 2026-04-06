"""
Empirical test of iterated commutator contraction in the Euclidean motion group E(n).

An element g = (A, a) with A in O(n), a in R^n acts by x -> Ax + a.
Group multiplication: (A,a)(B,b) = (AB, Ab + a)
Inverse:             (A,a)^{-1} = (A^T, -A^T a)
Commutator:          [g,h] = g h g^{-1} h^{-1}

We test whether iterated commutators c_k converge to the identity when the
rotational part A is close to I (small ||A - I||_F), regardless of the
translation vector a.

Two schemes are tested:
  Scheme 1 (left-iterated):  c_1 = [g,h],  c_{k+1} = [g, c_k]
  Scheme 2 (right-iterated): c_1 = [g,h],  c_{k+1} = [c_k, h]
"""

import numpy as np
from scipy.stats import special_ortho_group
import sys

np.set_printoptions(precision=6, linewidth=120)

# ---------------------------------------------------------------------------
# E(n) arithmetic
# ---------------------------------------------------------------------------

def multiply(g, h):
    """(A,a)(B,b) = (AB, Ab+a)"""
    A, a = g
    B, b = h
    return (A @ B, A @ b + a)

def inverse(g):
    """(A,a)^{-1} = (A^T, -A^T a)"""
    A, a = g
    At = A.T
    return (At, -At @ a)

def commutator(g, h):
    """[g,h] = g h g^{-1} h^{-1}"""
    return multiply(multiply(g, h), multiply(inverse(g), inverse(h)))

def identity(n):
    return (np.eye(n), np.zeros(n))

def rot_dist(g):
    """||R - I||_F"""
    return np.linalg.norm(g[0] - np.eye(g[0].shape[0]))

def trans_norm(g):
    """||a||"""
    return np.linalg.norm(g[1])

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_small_rotation(n, eps, rng):
    """Sample A in O(n) with ||A - I||_F approximately <= eps.

    We generate a skew-symmetric matrix S with ||S||_F ~ eps/sqrt(2),
    then exponentiate: A = exp(S).  For small S, ||exp(S)-I||_F ~ ||S||_F.
    """
    S = rng.standard_normal((n, n))
    S = (S - S.T) / 2  # skew-symmetric
    S *= eps / (np.linalg.norm(S) * np.sqrt(2) + 1e-30)
    # matrix exponential via eigendecomposition (S is skew-sym -> diag is imaginary)
    from scipy.linalg import expm
    A = expm(S)
    # project onto O(n) to remove numerical drift
    U, _, Vt = np.linalg.svd(A)
    A = U @ Vt
    return A

def sample_element(n, rot_eps, trans_scale, rng):
    """Sample g = (A, a) with ||A-I||_F ~ rot_eps, ||a|| ~ trans_scale."""
    A = sample_small_rotation(n, rot_eps, rng)
    a = rng.standard_normal(n)
    a *= trans_scale / (np.linalg.norm(a) + 1e-30)
    return (A, a)

# ---------------------------------------------------------------------------
# Iterated-commutator experiment
# ---------------------------------------------------------------------------

def run_trial(n, g, h, num_iters, scheme):
    """Run one iterated-commutator trial.  Returns arrays of rot_dist, trans_norm."""
    rd = np.zeros(num_iters)
    tn = np.zeros(num_iters)

    c = commutator(g, h)
    rd[0] = rot_dist(c)
    tn[0] = trans_norm(c)

    for k in range(1, num_iters):
        if scheme == 1:
            c = commutator(g, c)   # c_{k+1} = [g, c_k]
        else:
            c = commutator(c, h)   # c_{k+1} = [c_k, h]
        rd[k] = rot_dist(c)
        tn[k] = trans_norm(c)

    return rd, tn

# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(42)

    dims = [3, 5, 6, 11]
    rot_thresholds = [0.01, 0.05, 0.1, 0.3, 0.8]
    trans_scales = [0.1, 1.0, 10.0, 100.0]
    num_iters = 20
    num_h_samples = 3       # different h per (n, eps)
    num_trials_per = 3      # different g per (n, eps, h)
    schemes = [1, 2]

    print("=" * 100)
    print("ITERATED COMMUTATOR CONTRACTION IN E(n)")
    print("=" * 100)
    print(f"Dimensions:       {dims}")
    print(f"Rot thresholds:   {rot_thresholds}")
    print(f"Trans scales:     {trans_scales}")
    print(f"Iterations:       {num_iters}")
    print(f"h samples/config: {num_h_samples},  g trials/h: {num_trials_per}")
    print()

    # Collect summary data: for each (n, eps, scheme) -> did all trials converge?
    summary = {}

    for n in dims:
        print(f"\n{'#' * 100}")
        print(f"# DIMENSION n = {n}")
        print(f"{'#' * 100}")

        for eps in rot_thresholds:
            print(f"\n{'─' * 80}")
            print(f"  ||A - I||_F threshold ≈ {eps}")
            print(f"{'─' * 80}")

            for scheme in schemes:
                scheme_label = "Scheme 1: c_{k+1}=[g, c_k]" if scheme == 1 else "Scheme 2: c_{k+1}=[c_k, h]"
                print(f"\n  {scheme_label}")

                all_final_rot = []
                all_final_trans = []
                all_converged = []

                for ih in range(num_h_samples):
                    # h: another near-identity element (rot close to I, moderate translation)
                    h = sample_element(n, eps, 1.0, rng)
                    h_rd = rot_dist(h)

                    for it in range(num_trials_per):
                        for ts in trans_scales:
                            g = sample_element(n, eps, ts, rng)
                            actual_rot = rot_dist(g)
                            actual_trans = trans_norm(g)

                            rd, tn = run_trial(n, g, h, num_iters, scheme)

                            min_rot = np.min(rd)
                            converged = min_rot < 1e-10
                            all_final_rot.append(min_rot)
                            all_final_trans.append(np.min(tn))
                            all_converged.append(converged)

                            # Contraction ratio: geometric mean of rd[k+1]/rd[k] during decay phase
                            ratios = []
                            for j in range(len(rd)-1):
                                if rd[j] > 1e-12 and rd[j+1] < rd[j]:
                                    ratios.append(rd[j+1]/rd[j])
                            mean_ratio = np.exp(np.mean(np.log(ratios))) if ratios else float('nan')

                            # Print detailed trace for first h, first trial only
                            if ih == 0 and it == 0:
                                tag = "✓" if converged else "✗"
                                print(f"    ||a||={ts:7.1f}  ||A-I||={actual_rot:.6f}  "
                                      f"min_rot={min_rot:.2e}  min_trans={np.min(tn):.2e}  "
                                      f"ratio≈{mean_ratio:.4f}  {tag}")
                                if ts == trans_scales[0]:
                                    # print full trace for the smallest translation
                                    print(f"      iter:  {' '.join(f'{k:>9d}' for k in range(num_iters))}")
                                    print(f"      rot:   {' '.join(f'{v:9.2e}' for v in rd)}")
                                    print(f"      trans: {' '.join(f'{v:9.2e}' for v in tn)}")

                frac = np.mean(all_converged)
                mean_rot = np.mean(all_final_rot)
                mean_trans = np.mean(all_final_trans)
                summary[(n, eps, scheme)] = (frac, mean_rot, mean_trans)
                print(f"    → Converged: {frac*100:.0f}% ({sum(all_converged)}/{len(all_converged)})  "
                      f"mean min_rot={mean_rot:.2e}  mean min_trans={mean_trans:.2e}")

    # -----------------------------------------------------------------------
    # Summary table
    # -----------------------------------------------------------------------
    print(f"\n\n{'=' * 100}")
    print("SUMMARY TABLE")
    print(f"{'=' * 100}")
    print(f"{'n':>4s} {'eps':>6s} {'scheme':>8s} {'converged%':>12s} {'mean_min_rot':>16s} {'mean_min_trans':>16s}")
    print("-" * 70)
    for n in dims:
        for eps in rot_thresholds:
            for scheme in schemes:
                frac, mr, mt = summary[(n, eps, scheme)]
                print(f"{n:4d} {eps:6.2f} {scheme:8d} {frac*100:11.0f}% {mr:16.2e} {mt:16.2e}")
        print()

    # -----------------------------------------------------------------------
    # Translation-independence test
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 100}")
    print("TRANSLATION-INDEPENDENCE TEST")
    print("For fixed (n, eps, h, A), vary only ||a|| and compare convergence rates.")
    print(f"{'=' * 100}")

    for n in [3, 6, 11]:
        eps = 0.05
        A = sample_small_rotation(n, eps, rng)
        h = sample_element(n, eps, 1.0, rng)

        print(f"\n  n={n}, eps={eps}, ||A-I||_F = {np.linalg.norm(A - np.eye(n)):.6f}")
        print(f"  {'||a||':>10s}", end="")
        for k in range(num_iters):
            print(f"  rot[{k}]", end="")
        print()

        for ts in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            a = rng.standard_normal(n)
            a *= ts / (np.linalg.norm(a) + 1e-30)
            g = (A.copy(), a)
            rd, tn = run_trial(n, g, h, num_iters, scheme=1)
            print(f"  {ts:10.2f}", end="")
            for v in rd:
                print(f"  {v:.1e}", end="")
            print()

        print(f"\n  Translation norms at final iteration (scheme 1):")
        print(f"  {'||a||':>10s}  trans[final]")
        for ts in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            a = rng.standard_normal(n)
            a *= ts / (np.linalg.norm(a) + 1e-30)
            g = (A.copy(), a)
            rd, tn = run_trial(n, g, h, num_iters, scheme=1)
            print(f"  {ts:10.2f}  {tn[-1]:.2e}")

    # -----------------------------------------------------------------------
    # Large rotation control: show non-convergence
    # -----------------------------------------------------------------------
    print(f"\n\n{'=' * 100}")
    print("CONTROL: LARGE ROTATION (||A-I||_F ~ 1.0)")
    print(f"{'=' * 100}")
    for n in [3, 6]:
        for eps in [0.8, 1.2]:
            g = sample_element(n, eps, 1.0, rng)
            h = sample_element(n, eps, 1.0, rng)
            rd, tn = run_trial(n, g, h, num_iters, scheme=1)
            print(f"  n={n} eps={eps:.1f}  ||A-I||={rot_dist(g):.4f}  "
                  f"rot: {rd[0]:.2e} -> {rd[4]:.2e} -> {rd[9]:.2e} -> {rd[-1]:.2e}  "
                  f"trans: {tn[0]:.2e} -> {tn[-1]:.2e}")

    print("\n\nDone.")


if __name__ == "__main__":
    main()
