#!/usr/bin/env python3
"""Validation of the source-position sampler of generate_enfw_v3.py over the halo prior.

For halos drawn from the prior (two lens/source redshift pairs), source positions are drawn uniformly in
the bounding box of the caustics enlarged by 20 %, and the number of images found by the solver is
compared with whether the position lies inside the caustic polygons. Positions inside must give more
than one image and positions outside exactly one. Also reports how many halos the caustic finder does
not resolve and how many image sets are incomplete.
"""
import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_enfw_v3 as E
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
from lenstronomy.Util.param_util import phi_q2_ellipticity
from matplotlib.path import Path as MplPath

n_halo, n_pos = int(sys.argv[1]), int(sys.argv[2])
cosmo = E.lens_tools()["cosmo"]
rng = np.random.RandomState(7)
table, status, incomplete, t0 = {}, {"resolved": 0, "einstein_radius_below_min": 0, "critical_curves_not_resolved": 0}, 0, time.time()
unresolved = []
for z_l, z_s in ((0.5, 2.5), (1.2, 3.5)):
    lc = LensCosmo(z_lens=z_l, z_source=z_s, cosmo=cosmo)
    model = LensModel(["NFW_ELLIPSE_CSE"], z_lens=z_l, z_source=z_s, cosmo=cosmo); solver = LensEquationSolver(model)
    for _ in range(n_halo):
        m200 = 10 ** rng.uniform(13, 14.5); c = E.duffy2008_c200(m200, z_l) * 10 ** (0.15 * rng.standard_normal())
        q = rng.uniform(0.5, 1); phi = rng.uniform(0, np.pi)
        rs, a_rs = (float(v) for v in lc.nfw_physical2angle(M=m200, c=c)); te = E.circular_scales(rs, a_rs)[0]
        if te < 1e-3:
            status["einstein_radius_below_min"] += 1; continue
        e1, e2 = phi_q2_ellipticity(phi, q)
        kw = [dict(Rs=rs, alpha_Rs=a_rs, e1=float(e1), e2=float(e2), center_x=0.0, center_y=0.0)]
        cau = E.caustics(model, kw, te, phi)
        if cau is None:
            status["critical_curves_not_resolved"] += 1; unresolved.append((round(np.log10(m200), 2), round(c, 2), round(q, 2))); continue
        status["resolved"] += 1
        polys = [MplPath(np.vstack([cau[k], cau[k][:1]])) for k in ("radial", "tangential")]
        pts = np.vstack([cau["radial"], cau["tangential"]]); lo, hi = pts.min(0), pts.max(0)
        cand = (lo + hi) / 2 + 0.6 * (hi - lo) * rng.uniform(-1, 1, size=(n_pos, 2))
        inside = polys[0].contains_points(cand) | polys[1].contains_points(cand)
        for (bx, by), ins in zip(cand, inside):
            sol = E.solve_images(model, solver, kw, float(bx), float(by), cau["r_crit_max"], cau["r_radial_max"])
            n = 0 if sol is None else len(sol[0])
            key = ("inside" if ins else "outside", "one image" if n == 1 else "no image" if n == 0 else "several images")
            table[key] = table.get(key, 0) + 1
            incomplete += int(sol is not None and not sol[5])
print("halos:", status)
print("unresolved halos (log10 M200, c200, q):", unresolved)
print("positions (inside caustic polygons?, images found):", dict(sorted(table.items())))
print("incomplete image sets:", incomplete, " wall", round(time.time() - t0), "s")
