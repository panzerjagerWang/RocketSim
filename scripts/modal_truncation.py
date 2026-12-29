"""How much do the bending modes above the ones integrated in time (N_BEND)
matter, and how much of that do the residual modes put back? A finite-element
model of the loaded stack (Hermite beam, 2 DOF per node, consistent mass)
gives every free-free mode. Under a lateral force at the gimbal (the main
excitation of the bending), each mode k contributes
phi_k(base) phi_k'(x) / omega_k^2 to the quasi-static elastic deflection and
slope at x (the mode-acceleration form of the modal sum; summed over all
modes it is the static flexibility with inertia relief). Printed per fill:
the frequencies, the share of the gyro slope and tip deflection the modes
above N_BEND carry, and the error left in the simulator's sum of its own
modes -- N_BEND dynamic plus the residual ones (the rest of its Rayleigh-Ritz
basis and the gimbal Ritz vector): modal_truncation.py [ROCKET] [FILL ...]"""
import sys

import numpy as np

from rocketsim.sim.flex import N_BEND, N_MODES, FlexModel
from rocketsim.vehicle.model import VehicleModel


def fe_modes(m_strip, EI_strip, dx):
    """Free-free modes (omega, mass-normalised shapes over [w, w'] node DOFs)."""
    ne = len(m_strip)
    K = np.zeros((2 * ne + 2, 2 * ne + 2))
    M = np.zeros_like(K)
    for e in range(ne):
        h, ei = dx[e], EI_strip[e]
        k = ei / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                    [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
        me = m_strip[e] / 420.0 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                            [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
        ix = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(ix, ix)] += k
        M[np.ix_(ix, ix)] += me
    Lc = np.linalg.cholesky(M)
    Li = np.linalg.inv(Lc)
    w2, v = np.linalg.eigh(Li @ K @ Li.T)
    phi = Li.T @ v
    return np.sqrt(np.maximum(w2[2:], 0.0)), phi[:, 2:]          # skip the two rigid-body modes


def truncation(name="nezha_9r", fill=1.0):
    vm = VehicleModel(name)
    fm = FlexModel(vm)
    cfg = np.zeros(1, int)
    prop = (vm.el_prop0 * fill)[None]
    m = fm.mass_distribution(cfg, prop, vm.el_rcs_cap[None], None, None)[0]
    w, phi = fe_modes(np.maximum(m, 1e-3 * m.mean()), fm.EI[0], fm.dx[0])
    edges = fm.edges[0]
    st = vm.spec.stages[vm.bottom[0]]
    j_imu = int(np.argmin(np.abs(edges - (st.s0 + st.length - 0.5))))
    base = phi[0] / w ** 2                                         # w_k(base) / omega_k^2
    slope = base * phi[2 * j_imu + 1]
    tip = base * phi[-2]
    share = lambda c: float(np.abs(c[N_BEND:]).sum() / np.abs(c).sum())
    # The simulator's own modes (same mass distribution): N_BEND dynamic + residual.
    fs = fm.state(cfg, prop, vm.el_rcs_cap[None], None, None)
    xb, xi, xt = (np.array([[v]]) for v in (edges[0], edges[j_imu], edges[-1]))
    cb = fs.phi(xb)[0, 0] / (fs.M_g[0] * fs.omega[0] ** 2)
    s_rr, t_rr = cb * fs.dphi(xi)[0, 0], cb * fs.phi(xt)[0, 0]
    err = lambda c, ref: float(abs(c.sum() - ref.sum()) / abs(ref.sum()))
    return (w / (2 * np.pi), share(slope), share(tip), err(s_rr[:N_BEND], slope), err(t_rr[:N_BEND], tip),
            err(s_rr, slope), err(t_rr, tip), fs.omega[0] / (2 * np.pi))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "nezha_9r"
    for fill in [float(x) for x in sys.argv[2:]] or [1.0, 0.3, 0.05]:
        f, s_slope, s_tip, e6s, e6t, eas, eat, f_rr = truncation(name, fill)
        print(f"{name} fill {fill:4.2f}: FE modes 1-6 " + " ".join(f"{x:6.2f}" for x in f[:6]) + " Hz;"
              f" modes {N_BEND + 1}+ carry {100 * s_slope:5.2f} % of the gyro slope, {100 * s_tip:5.2f} % of the"
              f" tip deflection under a gimbal side force.\n    simulator: {N_BEND} modes alone miss {100 * e6s:5.2f} % / "
              f"{100 * e6t:5.2f} %; with the residual modes {N_BEND + 1}-{N_MODES} "
              f"({f_rr[N_BEND]:.0f}-{f_rr[-1]:.0f} Hz) {100 * eas:5.2f} % / {100 * eat:5.2f} %")
