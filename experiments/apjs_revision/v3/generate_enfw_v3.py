#!/usr/bin/env python3
"""v3 elliptical-NFW lens-profile robustness set on the evaluation sources of a v3 root.

Same construction as generate_pm_v3.py with a different lens: each galaxy-lensed source of
SIS_data_0228 (same BBH parameters and spins, sky position, lens and source redshift) is lensed
instead by an elliptical NFW halo (lenstronomy NFW_ELLIPSE_CSE; flat LCDM, H0 = 70, Om = 0.3):

  M200 ~ log-uniform [--m200-min, --m200-max] Msun (200 x critical density at the lens redshift)
  c200 = 5.71 (M200 / 2e12 h^-1 Msun)^-0.084 (1 + z_l)^-0.47 (Duffy et al. 2008), lognormal scatter --c-scatter-dex
  axis ratio q ~ uniform [--q-min, 1], position angle uniform
  source position uniform over the area of the source plane that gives more than one image
  (the area enclosed by the radial or the tangential caustic of the halo, both found numerically)

The lens parameters follow these priors; only the source position is weighted by the cross-section.
The lens equation is solved numerically; every image gets its magnification, arrival time and type
from the Hessian of the Fermat potential (minimum: Morse index 0, saddle: 1/2, maximum: 1). The pair
is formed from the two images with the largest network S/N (image 1 the louder); a source position whose
image set violates n_minima - n_saddles + n_maxima = 1 after a refined search is redrawn. A draw is
accepted when both reach network optimal S/N >= --snr-th from 20 Hz at their own arrival times (the
S/N definition of the ler selection) and --min-delay-s <= |delay| <= --max-delay-days. Up to
--max-tries lens draws per source; otherwise the source is skipped. The first-arriving image of the
lens sits at the arrival time of the source row. It is a robustness test of the galaxy-trained
networks, not a target population. Output: <root>/NFW_data_0228/ in the layout of SIS_data_0228.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_v3 as G  # noqa: E402

KEYS = ("mass_1", "mass_2", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "luminosity_distance",
        "theta_jn", "psi", "phase", "ra", "dec")
NFW_SEED_OFFSET = 90_000_000
NAMES = [f"{p}_{s}_{k}" for p in ("sig", "data") for s in "AB" for k in (1, 2)]
H0, OM0 = 70.0, 0.3
DAY = 86400.0
CUTS = ("einstein_radius_below_min", "critical_curves_not_resolved", "no_multiple_images", "image_set_incomplete", "delay_below_min",
        "delay_above_max",
        "snr_below_threshold")
LENS = {}


def duffy2008_c200(m200, z):
    """Concentration of Duffy et al. (2008), full sample, overdensity 200 x critical, z = 0-2."""
    return 5.71 * (m200 / (2.0e12 / (H0 / 100.0))) ** (-0.084) * (1.0 + z) ** (-0.47)


class TwoRedshiftCosmology:
    """astropy cosmology whose angular_diameter_distance also takes two redshifts, the call this lenstronomy
    version makes; with one redshift it is the astropy method, with two angular_diameter_distance_z1z2."""

    def __init__(self, cosmo):
        self._cosmo = cosmo

    def __getattr__(self, name):
        return getattr(self._cosmo, name)

    def angular_diameter_distance(self, z1, z2=None):
        if z2 is None:
            return self._cosmo.angular_diameter_distance(z1)
        return self._cosmo.angular_diameter_distance_z1z2(z1, z2)


def lens_tools():
    if not LENS:
        from astropy.cosmology import FlatLambdaCDM
        from lenstronomy.LensModel.Profiles.nfw import NFW
        LENS.update(cosmo=TwoRedshiftCosmology(FlatLambdaCDM(H0=H0, Om0=OM0)), nfw=NFW())
    return LENS


def circular_scales(rs, alpha_rs):
    """Einstein radius, radial critical radius and radial-caustic radius [arcsec] of the circular halo."""
    nfw = lens_tools()["nfw"]
    r = rs * np.logspace(-7, 1.5, 4000)
    alpha = nfw.derivatives(r, np.zeros_like(r), Rs=rs, alpha_Rs=alpha_rs)[0]
    inside = alpha > r
    if not inside.any() or inside.all():
        return 0.0, 0.0, 0.0
    k = int(np.nonzero(inside)[0].max())
    theta_e = float(np.interp(0.0, (r - alpha)[k:k + 2], r[k:k + 2]))
    j = int(np.argmax((alpha - r)[:k + 1]))
    return theta_e, float(r[j]), float((alpha - r)[j])


def det_a(model, kw, x, y):
    fxx, fxy, _, fyy = model.hessian(x, y, kw)
    return (1 - fxx) * (1 - fyy) - fxy ** 2


def caustics(model, kw, theta_e, phi0, n_phi=120, n_r=112, n_bisect=16):
    """Critical curves and caustics of the elliptical halo from rays through its centre.

    det(A) is positive inside the radial critical curve (the central image is a maximum), negative
    between the radial and the tangential critical curve and positive outside, so every ray crosses
    zero twice. The crossings are bracketed on a logarithmic grid out to 30 circular Einstein radii and
    refined by bisection; the rays include the axes of the halo, on which the cusps lie (offset by 1e-7
    rad, because the profile is not defined exactly on an axis). Returns the largest critical radius
    and the two caustics as closed polygons [arcsec], or None if a ray does not show two crossings,
    also after a closer look at the minimum of det(A) along it; such halos are counted and not used.
    """
    phi = phi0 + 1e-7 + np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    r = theta_e * np.logspace(-4, np.log10(30.0), n_r)
    cos, sin = np.cos(phi)[:, None], np.sin(phi)[:, None]
    det = det_a(model, kw, (r[None, :] * cos).ravel(), (r[None, :] * sin).ravel()).reshape(n_phi, n_r)
    change = det[:, :-1] * det[:, 1:] < 0
    if not np.isfinite(det).all() or (det[:, 0] <= 0).any() or (det[:, -1] <= 0).any():
        return None
    lo, hi, sign_lo = (np.empty((n_phi, 2)) for _ in range(3))
    for m in range(n_phi):
        n_change = int(change[m].sum())
        if n_change == 2:
            j = np.nonzero(change[m])[0]
            lo[m], hi[m], sign_lo[m] = r[j], r[j + 1], np.sign(det[m, j])
            continue
        # near the minor axis the two critical curves approach each other and can lie within one cell of
        # the grid, or touch: look closer at the minimum of det(A) along the ray
        k = int(np.argmin(det[m]))
        if n_change != 0 or k == 0 or k == n_r - 1:
            return None
        rf = np.geomspace(r[k - 1], r[k + 1], 256)
        df = det_a(model, kw, rf * cos[m, 0], rf * sin[m, 0])
        j = np.nonzero(df[:-1] * df[1:] < 0)[0]
        if len(j) == 2:
            lo[m], hi[m], sign_lo[m] = rf[j], rf[j + 1], np.sign(df[j])
        elif len(j) == 0 and df.min() < 1e-3:   # the curves touch within the resolution: one common point
            lo[m] = hi[m] = rf[int(np.argmin(df))]; sign_lo[m] = 1.0
        else:
            return None
    for _ in range(n_bisect):
        mid = np.sqrt(lo * hi)
        same = np.sign(det_a(model, kw, (mid * cos).ravel(), (mid * sin).ravel()).reshape(n_phi, 2)) == sign_lo
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    rc = np.sqrt(lo * hi)
    bx, by = model.ray_shooting((rc * cos).ravel(), (rc * sin).ravel(), kw)
    bx, by = bx.reshape(n_phi, 2), by.reshape(n_phi, 2)
    return dict(r_crit_max=float(rc.max()), r_radial_max=float(rc[:, 0].max()),
                radial=np.c_[bx[:, 0], by[:, 0]], tangential=np.c_[bx[:, 1], by[:, 1]])


def sample_inside_caustics(rng, cau, n):
    """n source positions uniform over the union of the areas enclosed by the two caustics."""
    from matplotlib.path import Path as MplPath
    polys = [MplPath(np.vstack([cau[k], cau[k][:1]])) for k in ("radial", "tangential")]
    pts = np.vstack([cau["radial"], cau["tangential"]])
    lo, hi = pts.min(0), pts.max(0)
    out = np.empty((0, 2))
    for _ in range(200):
        cand = lo + (hi - lo) * rng.uniform(size=(8 * n, 2))
        out = np.vstack([out, cand[polys[0].contains_points(cand) | polys[1].contains_points(cand)]])
        if len(out) >= n:
            break
    return out[:n]


def solve_images(model, solver, kw, bx, by, r_crit, r_radial):
    """Images of a source at (bx, by): x, y, magnification, arrival time [s], Morse index (by arrival time)
    and whether the set is complete.

    Two searches are merged: a grid over 1.6 times the largest critical radius, and a finer one over the
    region inside the radial critical curve, where the central image lies. A set is complete when it
    satisfies n_minima - n_saddles + n_maxima = 1; if it does not, the outer search is repeated on a grid
    four times finer (two images merging at a critical curve fall into one cell of the coarse grid).
    """
    def search(window, cell):
        x, y = solver.image_position_from_source(bx, by, kw, min_distance=cell, search_window=window,
                                                 precision_limit=1e-12, num_iter_max=200, arrival_time_sort=False)
        return np.atleast_1d(x), np.atleast_1d(y)

    def classify(x, y):
        keep = []
        for i in range(len(x)):  # the two searches overlap: one entry per image
            if all(np.hypot(x[i] - x[j], y[i] - y[j]) > 1e-6 * r_crit for j in keep):
                keep.append(i)
        x, y = x[keep], y[keep]
        fxx, fxy, _, fyy = model.hessian(x, y, kw)
        det, trace = (1 - fxx) * (1 - fyy) - fxy ** 2, 2 - fxx - fyy
        morse = np.where(det < 0, 0.5, np.where(trace > 0, 0.0, 1.0))
        return x, y, morse, int((morse == 0).sum() - (morse == 0.5).sum() + (morse == 1).sum()) == 1

    xo, yo = search(3.2 * r_crit, r_crit / 25.0)
    xi, yi = search(2.6 * r_radial, r_radial / 20.0)
    x, y, morse, complete = classify(np.r_[xo, xi], np.r_[yo, yi])
    if not complete:
        xo, yo = search(3.2 * r_crit, r_crit / 100.0)
        x, y, morse, complete = classify(np.r_[xo, xi], np.r_[yo, yi])
    if len(x) == 0:
        return None
    mu = np.atleast_1d(model.magnification(x, y, kw))
    t = np.atleast_1d(model.arrival_time(x, y, kw, x_source=bx, y_source=by)) * DAY
    order = np.argsort(t)
    return x[order], y[order], mu[order], t[order] - t.min(), morse[order], complete


def draw_lens(rng, z_l, z_s, opts):
    """One halo from the priors and one source position inside its multiple-image area, or (None, reason)."""
    from lenstronomy.Cosmo.lens_cosmo import LensCosmo
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
    from lenstronomy.Util.param_util import phi_q2_ellipticity
    tools = lens_tools()
    key = (round(z_l, 9), round(z_s, 9))
    if tools.get("key") != key:  # the redshifts are those of the source row: build the models once per source
        model = LensModel(["NFW_ELLIPSE_CSE"], z_lens=z_l, z_source=z_s, cosmo=tools["cosmo"])
        tools.update(key=key, model=model, solver=LensEquationSolver(model),
                     lens_cosmo=LensCosmo(z_lens=z_l, z_source=z_s, cosmo=tools["cosmo"]))
    m200 = 10 ** rng.uniform(np.log10(opts["m200_min"]), np.log10(opts["m200_max"]))
    c200 = duffy2008_c200(m200, z_l) * 10 ** (opts["c_scatter_dex"] * rng.standard_normal())
    q = rng.uniform(opts["q_min"], 1.0)
    phi = rng.uniform(0.0, np.pi)
    rs, alpha_rs = (float(v) for v in tools["lens_cosmo"].nfw_physical2angle(M=m200, c=c200))
    theta_e, r_rad, beta_rad = circular_scales(rs, alpha_rs)
    lens = dict(m200=m200, c200=c200, q=q, phi=phi, rs_arcsec=rs, alpha_rs_arcsec=alpha_rs, theta_e_arcsec=theta_e,
                radial_caustic_arcsec=beta_rad)
    if theta_e < opts["theta_e_min"]:
        return None, "einstein_radius_below_min"
    e1, e2 = phi_q2_ellipticity(phi, q)
    kw = [dict(Rs=rs, alpha_Rs=alpha_rs, e1=float(e1), e2=float(e2), center_x=0.0, center_y=0.0)]
    cau = caustics(tools["model"], kw, theta_e, phi)
    if cau is None:
        return None, "critical_curves_not_resolved"
    r_crit = cau["r_crit_max"]
    lens.update(critical_radius_max_arcsec=r_crit,
                caustic_radius_max_arcsec=float(max(np.hypot(*cau[k].T).max() for k in ("radial", "tangential"))))
    incomplete = 0
    for pos_try, (bx, by) in enumerate(sample_inside_caustics(rng, cau, opts["pos_tries"])):
        sol = solve_images(tools["model"], tools["solver"], kw, float(bx), float(by), r_crit, cau["r_radial_max"])
        if sol is not None and len(sol[0]) >= 2 and sol[5]:
            lens.update(beta_x_arcsec=float(bx), beta_y_arcsec=float(by), y=float(np.hypot(bx, by) / theta_e), pos_tries=pos_try + 1,
                        positions_with_incomplete_image_set=incomplete)
            return (lens, sol[:5]), None
        incomplete += int(sol is not None and len(sol[0]) >= 2)
    if incomplete:
        return None, "image_set_incomplete"
    return None, "no_multiple_images"


def net_snr20(fd, params):
    tot = 0.0
    for j, ifo in enumerate(G.W["ifos"]):
        ifo.strain_data.start_time = params["geocent_time"] - (G.FRAME_S - G.TAIL_S)
        p2 = np.abs(ifo.get_detector_response(fd, params) * G.W["whiten"][j]) ** 2
        tot += 2.0 / G.N * float((p2 * G.W["band20"]).sum())
    return float(np.sqrt(tot))


def work(task):
    start, stop, rows, n_total, out_root, opts = task
    arrs = G.open_arrays(Path(out_root) / "NFW_data_0228", NAMES, n_total, len(G.W["ifos"]), "r+") if opts["write"] else None
    recs = []
    for i in range(start, stop):
        row = rows[i - start]
        rec = {"catalog_index": i, "source_catalog_index": int(row["catalog_index"]), "accepted": False}
        base = {k: float(row[k]) for k in KEYS}
        t0, z_l, z_s = float(row["geocent_time"]), float(row["zl"]), float(row["zs"])
        fails = Counter()
        try:
            mc = (base["mass_1"] * base["mass_2"]) ** 0.6 / (base["mass_1"] + base["mass_2"]) ** 0.2
            G.W["wfg"].waveform_arguments["minimum_frequency"] = max(G.W["fmin"], float(G.f_at_time(mc, G.MAX_INSPIRAL_S)))
            fd = G.W["wfg"].frequency_domain_strain(dict(base, geocent_time=t0, magnification=1.0, morse_index=0.0))
            rng = np.random.RandomState(opts["seed"] + 1000 * i)
            acc = None
            for attempt in range(opts["max_tries"]):
                drawn, reason = draw_lens(rng, z_l, z_s, opts)
                if drawn is None:
                    fails[reason] += 1
                    continue
                lens, (x, y, mu, t, morse) = drawn
                snr = np.array([np.sqrt(abs(m)) * net_snr20(fd, dict(base, geocent_time=t0 + dt)) for m, dt in zip(mu, t)])
                a, b = np.argsort(-snr)[:2]
                delay = float(t[b] - t[a])
                if abs(delay) < opts["min_delay_s"]:
                    fails["delay_below_min"] += 1
                elif abs(delay) > opts["max_delay_s"]:
                    fails["delay_above_max"] += 1
                elif snr[b] < opts["snr_th"]:
                    fails["snr_below_threshold"] += 1
                else:
                    acc = (lens, a, b, x, y, mu, t, morse, snr, attempt + 1)
                    break
            rec.update({f"rejected_{c}": int(fails[c]) for c in CUTS})
            if acc is not None:
                lens, a, b, x, y, mu, t, morse, snr, tries = acc
                rec.update(accepted=True, tries=tries, **lens, zl=z_l, zs=z_s,
                           n_images=int(len(mu)), n_images_above_threshold=int((snr >= opts["snr_th"]).sum()),
                           image_types="|".join("I" if m == 0 else "II" if m == 0.5 else "III" for m in morse),
                           image_magnifications="|".join(f"{m:.6g}" for m in mu),
                           image_times_s="|".join(f"{v:.6g}" for v in t),
                           mu_1=float(mu[a]), mu_2=float(mu[b]), morse_1=float(morse[a]), morse_2=float(morse[b]),
                           type_1=int(2 * morse[a]) + 1, type_2=int(2 * morse[b]) + 1,
                           delay_s=float(t[b] - t[a]), brighter_arrives_first=bool(t[a] < t[b]),
                           snr_net20_select_1=float(snr[a]), snr_net20_select_2=float(snr[b]),
                           **{k: float(row[k]) for k in G.SOURCE_COLUMNS}, mass_1=base["mass_1"], mass_2=base["mass_2"])
                rec["geocent_time"] = t0 + float(t[a])  # arrival time of image 1
                rec["first_image_time"] = t0
                for k, j in enumerate((a, b), start=1):
                    seed = G.ROLE_SEED["0228"] + NFW_SEED_OFFSET + 10 * i + k
                    if arrs is None:
                        continue
                    ev = G.make_event(dict(base, geocent_time=t0 + float(t[j]), magnification=float(mu[j]),
                                           morse_index=float(morse[j])), seed)
                    for s in "AB":
                        arrs[f"sig_{s}_{k}"][i] = ev[f"sig_{s}"]; arrs[f"data_{s}_{k}"][i] = ev[f"data_{s}"]
                    rec[f"snr_net_{k}"] = float(np.sqrt((ev["snr_det"] ** 2).sum()))
                    rec[f"snr_net20_{k}"] = float(np.sqrt((ev["snr20_det"] ** 2).sum()))
                    rec[f"snr_best_det_{k}"] = float(ev["snr_det"].max())
                    rec[f"best_det_{k}"] = G.W["names"][int(np.argmax(ev["snr_det"]))]
                    rec[f"snr_win_A_{k}"] = ev["snr_win_A"]; rec[f"snr_win_B_{k}"] = ev["snr_win_B"]
                    rec[f"f_start_{k}"] = ev["f_start"]; rec[f"noise_seed_{k}"] = seed
                    for name, v in zip(G.W["names"], ev["snr_det"]):
                        rec[f"snr_{name}_{k}"] = float(v)
        except Exception as err:  # waveform or solver failure: the source is skipped and recorded
            rec["failure"] = f"{type(err).__name__}: {str(err)[:200]}"; rec["accepted"] = False
        recs.append(rec)
    if arrs is not None:
        for a_ in arrs.values():
            a_.flush()
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=list(G.CONFIGS), required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--m200-min", type=float, default=1e13)
    ap.add_argument("--m200-max", type=float, default=10 ** 14.5)
    ap.add_argument("--c-scatter-dex", type=float, default=0.15)
    ap.add_argument("--q-min", type=float, default=0.5)
    ap.add_argument("--pos-tries", type=int, default=4, help="source positions inside the caustics tried per halo")
    ap.add_argument("--theta-e-min", type=float, default=1e-3, help="arcsec; smaller halos are not solved (delays far below the minimum)")
    ap.add_argument("--snr-th", type=float, default=8.0)
    ap.add_argument("--min-delay-s", type=float, default=G.FRAME_S)
    ap.add_argument("--max-delay-days", type=float, default=365.0)
    ap.add_argument("--max-tries", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--approximant", default="IMRPhenomXPHM")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=None, help="first n sources only (tests)")
    ap.add_argument("--dry-run", action="store_true", help="draw and select lenses only; write a table, no strain")
    ap.add_argument("--out-table", default=None, help="with --dry-run: csv of the per-source records")
    a = ap.parse_args()
    t0 = time.time()
    root = Path(a.root)
    src = pd.read_csv(root / "SIS_data_0228" / "pair_meta.csv")
    if a.n_max:
        src = src.iloc[:a.n_max]
    rows, n = src.to_dict("records"), len(src)
    base = root / "NFW_data_0228"
    n_det = len(G.CONFIGS[a.config]["psd"])
    if not a.dry_run:
        base.mkdir(parents=True, exist_ok=True)
        G.open_arrays(base, NAMES, n, n_det, "w+")
    opts = dict(seed=a.seed, m200_min=a.m200_min, m200_max=a.m200_max, c_scatter_dex=a.c_scatter_dex, q_min=a.q_min,
                pos_tries=a.pos_tries, theta_e_min=a.theta_e_min, snr_th=a.snr_th,
                min_delay_s=a.min_delay_s, max_delay_s=a.max_delay_days * DAY, max_tries=a.max_tries, write=not a.dry_run)
    tasks = [(s, min(n, s + a.chunk), rows[s:min(n, s + a.chunk)], n, str(root), opts) for s in range(0, n, a.chunk)]
    recs = []
    with Pool(a.workers, initializer=G.init_worker, initargs=(a.config, a.approximant)) as pool:
        for part in pool.imap_unordered(work, tasks):
            recs += part
            if len(recs) % (20 * a.chunk) < a.chunk:
                print(f"  {len(recs)}/{n} sources {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(recs).sort_values("catalog_index").reset_index(drop=True)
    acc = df[df.accepted].reset_index(drop=True).copy()
    rejected = {c: int(df[f"rejected_{c}"].fillna(0).sum()) for c in CUTS if f"rejected_{c}" in df}
    summary = {"n_sources": int(n), "n_accepted": int(len(acc)), "n_failed": int(df["failure"].notna().sum()) if "failure" in df else 0,
               "lens_draws_rejected_by_cut": rejected,
               "mean_tries_accepted": float(acc.tries.mean()) if len(acc) else None,
               "mean_positions_tried_accepted": float(acc.pos_tries.mean()) if len(acc) else None,
               "accepted_after_a_position_with_incomplete_image_set": int((acc.positions_with_incomplete_image_set > 0).sum()) if len(acc) else 0}
    if a.dry_run:
        if a.out_table:
            df.to_csv(a.out_table, index=False)
        print(json.dumps(summary, indent=1)); print(f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return
    df[["catalog_index", "source_catalog_index", "accepted"] + [f"rejected_{c}" for c in CUTS if f"rejected_{c}" in df]
       + (["failure"] if "failure" in df else [])].to_csv(base / "acceptance.csv", index=False)
    keep = df.index[df.accepted].to_numpy()
    G.compact(base, NAMES, keep)
    acc["catalog_index"] = np.arange(len(acc))
    acc = acc.drop(columns=[c for c in acc.columns if c.startswith("rejected_") or c in ("accepted", "failure")])
    acc.to_csv(base / "pair_meta.csv", index=False)
    pd.DataFrame({"mu_0": acc.mu_1, "mu_1": acc.mu_2, "t_d": acc.delay_s}).to_csv(base / "lens.csv", index=False)
    pd.DataFrame({"z_l": acc.zl, "z_s": acc.zs, "M200(Msun)": acc.m200, "c200": acc.c200, "q": acc.q, "y": acc.y}).to_csv(
        base / "lens_params.csv", index=False)
    acc[G.SOURCE_COLUMNS].to_csv(base / "source_samples.csv", index=False)
    for k in (1, 2):
        np.save(base / f"NFW_optimal_SNR_{k}.npy", acc[f"snr_net_{k}"].to_numpy(np.float64))
    import astropy, bilby, lal, lenstronomy
    meta = {"config": a.config, "family_label": "NFW",
            "purpose": "lens-profile robustness test of the galaxy-trained networks; not a target population",
            "sources": "the BBH sources of SIS_data_0228 (parameters, spins, sky position, lens and source redshift); "
                       "the first-arriving image of the halo sits at the arrival time of the source row",
            "lens_model": "lenstronomy NFW_ELLIPSE_CSE, single plane", "cosmology": f"flat LCDM, H0 = {H0}, Om0 = {OM0}",
            "m200_prior": f"log-uniform [{a.m200_min:g}, {a.m200_max:g}] Msun, 200 x critical density at the lens redshift",
            "c200_prior": f"Duffy et al. (2008) 5.71 (M200 / 2e12 h^-1 Msun)^-0.084 (1 + z)^-0.47, lognormal scatter {a.c_scatter_dex} dex",
            "axis_ratio_prior": f"uniform [{a.q_min}, 1], position angle uniform",
            "source_position": "uniform over the area enclosed by the radial or the tangential caustic of the halo (found numerically on "
                               f"120 rays; up to {a.pos_tries} positions per halo); lens parameters are not weighted by cross-section",
            "pair": "the two images with the largest network optimal S/N from 20 Hz (image 1 the louder)",
            "acceptance": "both images network optimal S/N >= snr_th from 20 Hz at their own arrival times and "
                          "min_delay_s <= |delay| <= max_delay_days",
            "snr_th": a.snr_th, "min_delay_s": a.min_delay_s, "max_delay_days": a.max_delay_days, "theta_e_min_arcsec": a.theta_e_min,
            "max_tries": a.max_tries, "seed": a.seed, "noise_seed": f"ROLE_SEED['0228'] + {NFW_SEED_OFFSET} + 10 i + k",
            **summary, "layout": "as SIS_data_0228 (generate_v3.py)",
            "software": {"lenstronomy": lenstronomy.__version__, "astropy": astropy.__version__, "bilby": bilby.__version__,
                         "lal": lal.__version__, "numpy": np.__version__}, "wall_s": time.time() - t0}
    (base / "generation_meta_nfw_v3.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(summary, indent=1))
    print(f"accepted {len(acc)}/{n} sources in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
