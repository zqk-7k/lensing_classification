#!/usr/bin/env python3
"""How much does the rotation of the Earth during the in-band signal change the detector response?

The v3 catalogs evaluate the antenna patterns and the geocenter delay once, at the merger time
(bilby's get_detector_response). For a sample of catalog events this script rebuilds the response with
both evaluated at the time t(f) at which the dominant mode passes frequency f (leading-order chirp
time, capped at the 120 s the catalogs keep), and compares the two in each detector network:

  snr_ratio      network optimal S/N, time-dependent / fixed
  mismatch       1 - normalized network overlap of the two responses
  mismatch_tphi  the same, maximized over a common time shift and phase (what a search absorbs)

Run with the python of the generation environment (bilby):
  antenna_rotation_check.py --config ET --meta <root>/Unlensed_data_0228/event_meta.csv --n 2000 --out <json>
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

FS, FRAME_S, TAIL_S, F_REF, MAX_INSPIRAL_S = 2048, 128, 0.5, 20.0, 120.0
MTSUN = 4.925490947e-6
CONFIGS = {
    "ET": dict(ifos=["ET"], psd={"ET1": ("psd", "ET_D_psd.txt"), "ET2": ("psd", "ET_D_psd.txt"), "ET3": ("psd", "ET_D_psd.txt")}, fmin=5.0),
    "O4": dict(ifos=["H1", "L1", "V1"], psd={"H1": ("asd", "aLIGO_O4_high_asd.txt"), "L1": ("asd", "aLIGO_O4_high_asd.txt"),
                                             "V1": ("asd", "AdV_asd.txt")}, fmin=20.0),
}
KEYS = ("mass_1", "mass_2", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "luminosity_distance", "theta_jn", "psi", "phase", "ra", "dec")
W = {}


def chirp_time(mc, f):
    return 5.0 / 256.0 * (np.pi * f) ** (-8.0 / 3.0) * (mc * MTSUN) ** (-5.0 / 3.0)


def init(config):
    import bilby
    bilby.core.utils.logger.setLevel("ERROR")
    spec = CONFIGS[config]
    ifos = bilby.gw.detector.InterferometerList(spec["ifos"])
    for ifo in ifos:
        kind, name = spec["psd"][ifo.name]
        ifo.power_spectral_density = (bilby.gw.detector.PowerSpectralDensity(asd_file=name) if kind == "asd"
                                      else bilby.gw.detector.PowerSpectralDensity(psd_file=name))
        ifo.minimum_frequency = spec["fmin"]; ifo.maximum_frequency = FS / 2
        ifo.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=FRAME_S, start_time=0.0)
    f = ifos[0].frequency_array
    W.update(ifos=ifos, f=f, fmin=spec["fmin"], band=(f >= spec["fmin"]) & (f < FS / 2))
    W["wfg"] = bilby.gw.waveform_generator.WaveformGenerator(
        sampling_frequency=FS, duration=FRAME_S, frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        waveform_arguments=dict(waveform_approximant="IMRPhenomXPHM", reference_frequency=F_REF, minimum_frequency=spec["fmin"]))


def one(row):
    ifos, f, band = W["ifos"], W["f"], W["band"]
    p = {k: float(row[k]) for k in KEYS}
    tc = float(row["geocent_time"])
    mc = (p["mass_1"] * p["mass_2"]) ** 0.6 / (p["mass_1"] + p["mass_2"]) ** 0.2
    f_start = max(W["fmin"], float((chirp_time(mc, 1.0) / MAX_INSPIRAL_S) ** (3.0 / 8.0)))
    W["wfg"].waveform_arguments["minimum_frequency"] = f_start
    try:
        h = W["wfg"].frequency_domain_strain(p)
    except Exception:
        return None
    if h is None:
        return None
    use = band & (f >= f_start)
    ff = f[use]
    tau = np.minimum(chirp_time(mc, ff), MAX_INSPIRAL_S)          # time before merger at frequency f
    grid = np.linspace(0.0, MAX_INSPIRAL_S, 49)                   # antenna patterns tabulated every 2.5 s
    num = 0.0 + 0.0j; n_fix = 0.0; n_var = 0.0
    lags = np.linspace(-2e-3, 2e-3, 161)
    corr = np.zeros(len(lags), complex)
    for ifo in ifos:
        psd = ifo.power_spectral_density_array[use]
        fp = np.array([ifo.antenna_response(p["ra"], p["dec"], tc - g, p["psi"], "plus") for g in grid])
        fx = np.array([ifo.antenna_response(p["ra"], p["dec"], tc - g, p["psi"], "cross") for g in grid])
        dt = np.array([ifo.time_delay_from_geocenter(p["ra"], p["dec"], tc - g) for g in grid])
        hp, hx = h["plus"][use], h["cross"][use]
        fixed = (fp[0] * hp + fx[0] * hx) * np.exp(-2j * np.pi * ff * dt[0])
        varying = (np.interp(tau, grid, fp) * hp + np.interp(tau, grid, fx) * hx) * np.exp(-2j * np.pi * ff * np.interp(tau, grid, dt))
        w = 1.0 / psd
        n_fix += float((np.abs(fixed) ** 2 * w).sum()); n_var += float((np.abs(varying) ** 2 * w).sum())
        cross = np.conj(fixed) * varying * w
        num += cross.sum()
        corr += np.array([(cross * np.exp(2j * np.pi * ff * lag)).sum() for lag in lags])
    norm = np.sqrt(n_fix * n_var)
    return {"snr_ratio": float(np.sqrt(n_var / n_fix)), "mismatch": float(1.0 - num.real / norm),
            "mismatch_tphi": float(1.0 - np.abs(corr).max() / norm), "duration_s": float(tau.max()),
            "f_start": f_start, "chirp_mass_det": float(mc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ET"); ap.add_argument("--meta", required=True)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261126); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.read_csv(a.meta)
    meta = meta[~meta.failed.astype(bool)]
    rows = meta.sample(min(a.n, len(meta)), random_state=a.seed).to_dict("records")
    with Pool(a.workers, initializer=init, initargs=(a.config,)) as pool:
        res = [r for r in pool.imap(one, rows, chunksize=8) if r is not None]
    d = pd.DataFrame(res)
    q = lambda x: [float(v) for v in np.quantile(x, [0.05, 0.5, 0.95, 0.99, 1.0])]
    out = {"config": a.config, "meta": a.meta, "events": len(d), "quantiles": "5 %, 50 %, 95 %, 99 %, max",
           "abs_snr_ratio_minus_1": q(np.abs(d.snr_ratio - 1)), "mismatch": q(d.mismatch), "mismatch_tphi": q(d.mismatch_tphi),
           "duration_s": q(d.duration_s), "fraction_at_120s_cap": float((d.duration_s >= MAX_INSPIRAL_S - 1e-6).mean()),
           "fraction_f_start_above_fmin": float((d.f_start > CONFIGS[a.config]["fmin"] + 1e-9).mean())}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    d.to_csv(a.out.replace(".json", ".csv"), index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
