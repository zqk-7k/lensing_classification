#!/usr/bin/env python3
"""Checks of the lens solver used by generate_enfw_v3.py (run with the generation environment).

1. Einstein radius of a circular NFW halo from the lenstronomy angles against an independent
   evaluation of the projected NFW mass (mean convergence 1 inside the Einstein radius).
2. Images of a circular halo for a source near the axis: at +- the Einstein radius, plus a central image.
3. Elliptical halos: source positions inside the numerically found caustics must give more than one
   image and positions outside exactly one; number, parity and types of the images.
"""
import sys, time
from pathlib import Path
import numpy as np
from astropy import constants as const, units as u

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_enfw_v3 as E

from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
from lenstronomy.Util.param_util import phi_q2_ellipticity

cosmo = E.lens_tools()["cosmo"]   # two-redshift wrapper for lenstronomy
astro = cosmo._cosmo               # the astropy cosmology itself, for the independent calculation
ARCSEC = np.pi / 180 / 3600


def theta_e_independent(m200, c, z_l, z_s):
    rho_c = astro.critical_density(z_l).to(u.Msun / u.Mpc ** 3).value
    r200 = (3 * m200 / (4 * np.pi * 200 * rho_c)) ** (1 / 3)            # Mpc
    rs = r200 / c
    rho_s = 200.0 / 3.0 * rho_c * c ** 3 / (np.log(1 + c) - c / (1 + c))
    d_l, d_s = astro.angular_diameter_distance(z_l).value, astro.angular_diameter_distance(z_s).value
    d_ls = astro.angular_diameter_distance_z1z2(z_l, z_s).value
    sigma_cr = (const.c ** 2 / (4 * np.pi * const.G)).to(u.Msun / u.Mpc).value * d_s / (d_l * d_ls)

    def mean_kappa(theta):
        x = theta * ARCSEC * d_l / rs
        h = np.log(x / 2) + np.where(x < 1, np.arccosh(1 / np.minimum(x, 1 - 1e-12)) / np.sqrt(np.abs(1 - x ** 2) + 1e-300),
                                     np.arccos(1 / np.maximum(x, 1 + 1e-12)) / np.sqrt(np.abs(x ** 2 - 1) + 1e-300))
        return 4 * np.pi * rho_s * rs ** 3 * h / (np.pi * (theta * ARCSEC * d_l) ** 2 * sigma_cr)

    th = np.logspace(-4, 2, 200000)
    k = mean_kappa(th)
    i = np.nonzero(k > 1)[0].max()
    return float(np.interp(1.0, k[i:i + 2][::-1], th[i:i + 2][::-1]))


print("1. Einstein radius [arcsec]: lenstronomy angles vs independent projected-mass calculation")
for m200, c, z_l, z_s in ((1e14, 5.0, 0.5, 2.0), (10 ** 14.5, 4.0, 0.8, 3.0), (10 ** 13.5, 6.0, 0.3, 1.5), (1e13, 7.0, 0.5, 2.5)):
    lc = LensCosmo(z_lens=z_l, z_source=z_s, cosmo=cosmo)
    rs, a_rs = lc.nfw_physical2angle(M=m200, c=c)
    te, r_rad, b_rad = E.circular_scales(float(rs), float(a_rs))
    ti = theta_e_independent(m200, c, z_l, z_s)
    print(f"   M200 {m200:.2e} c {c} z_l {z_l} z_s {z_s}: Rs {rs:.3f} alpha_Rs {a_rs:.4f}  theta_E {te:.5f} vs {ti:.5f} "
          f"(ratio {te / ti:.5f})  radial crit {r_rad:.5f}  radial caustic {b_rad:.5f}")

print("2. circular halo, source at 0.02 radial-caustic radii")
m200, c, z_l, z_s = 1e14, 5.0, 0.5, 2.0
lc = LensCosmo(z_lens=z_l, z_source=z_s, cosmo=cosmo)
rs, a_rs = (float(v) for v in lc.nfw_physical2angle(M=m200, c=c))
te, r_rad, b_rad = E.circular_scales(rs, a_rs)
model = LensModel(["NFW_ELLIPSE_CSE"], z_lens=z_l, z_source=z_s, cosmo=cosmo); solver = LensEquationSolver(model)
kw = [dict(Rs=rs, alpha_Rs=a_rs, e1=0.0, e2=0.0, center_x=0.0, center_y=0.0)]
cau = E.caustics(model, kw, te, 0.0)
r_crit = cau["r_crit_max"]
print(f"   circular halo: largest critical radius {r_crit:.5f} (theta_E {te:.5f}); radial caustic radius from the rays "
      f"{np.hypot(*cau['radial'].T).min():.5f}-{np.hypot(*cau['radial'].T).max():.5f} (profile: {b_rad:.5f}); "
      f"tangential caustic radius {np.hypot(*cau['tangential'].T).max():.2e} (a point)")
x, y, mu, t, morse, complete = E.solve_images(model, solver, kw, 0.02 * b_rad, 0.0, r_crit, cau["r_radial_max"])
print(f"   image set complete: {complete}")
for row in zip(x, y, mu, t, morse):
    print("   x %.5f y %.5f  mu %.4g  t %.4g s  Morse %.1f" % row)
print(f"   images at |x| / theta_E: {np.round(np.abs(x) / te, 4)}")

print("3. elliptical halos: 120 source positions uniform in the bounding box of the caustics (enlarged by 20 %): inside the caustic polygons vs number of images")
from matplotlib.path import Path as MplPath
rng = np.random.RandomState(1)
for q in (0.5, 0.7, 0.9):
    for m200, c in ((1e14, 5.0), (10 ** 13.3, 8.0)):
        rs, a_rs = (float(v) for v in lc.nfw_physical2angle(M=m200, c=c))
        te, r_rad, b_rad = E.circular_scales(rs, a_rs)
        phi0 = 0.3
        e1, e2 = phi_q2_ellipticity(phi0, q)
        kw = [dict(Rs=rs, alpha_Rs=a_rs, e1=float(e1), e2=float(e2), center_x=0.0, center_y=0.0)]
        t0 = time.time(); cau = E.caustics(model, kw, te, phi0); t_cau = time.time() - t0
        polys = [MplPath(np.vstack([cau[k], cau[k][:1]])) for k in ("radial", "tangential")]
        pts = np.vstack([cau["radial"], cau["tangential"]]); lo, hi = pts.min(0), pts.max(0); mid, half = (lo + hi) / 2, 0.6 * (hi - lo)
        cand = mid + half * rng.uniform(-1, 1, size=(120, 2))
        inside = polys[0].contains_points(cand) | polys[1].contains_points(cand)
        table, types, n_incomplete, t0 = {}, {}, 0, time.time()
        for (bx, by), ins in zip(cand, inside):
            sol = E.solve_images(model, solver, kw, bx, by, cau["r_crit_max"], cau["r_radial_max"])
            n = 0 if sol is None else len(sol[0])
            table[(bool(ins), n)] = table.get((bool(ins), n), 0) + 1
            n_incomplete += int(sol is not None and not sol[5])
            if n >= 2:
                key = "".join(str(int(2 * m)) for m in sorted(sol[4])); types[key] = types.get(key, 0) + 1
        drawn = E.sample_inside_caustics(np.random.RandomState(2), cau, 5)
        print(f"   q {q} M200 {m200:.1e} c {c}: theta_E {te:.4f} r_crit {cau['r_crit_max']:.4f} radial caustic r_max {np.hypot(*cau['radial'].T).max():.4f} "
              f"tangential r_max {np.hypot(*cau['tangential'].T).max():.4f} ({t_cau * 1e3:.0f} ms)  (inside polygons, images): count {dict(sorted(table.items()))}  "
              f"Morse sets (0=min,1=saddle,2=max) {types}  {(time.time() - t0) / 120 * 1e3:.0f} ms per solve; incomplete image sets {n_incomplete}; sampler returned {len(drawn)} points", flush=True)
