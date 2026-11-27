#!/usr/bin/env python3
"""Sign of the Morse phase factor in the Fourier convention of the waveform generator.

The geometrical-optics factor of image j is written |mu_j|^(1/2) exp[2 pi i f t_j - i pi n_j sgn(f)] by
Dai & Venumadhav (2017) and Ezquiaga et al. (2021), who define the Fourier transform with exp(+2 pi i f t);
a type-II image (n_j = 1/2) of a signal A(t) cos Phi(t) is then A(t) cos[Phi(t) + pi/2] (Ezquiaga et al.,
Eq. 21). LALSuite and bilby define the transform with exp(-2 pi i f t), which is also numpy's rfft, and in
that convention the same image is obtained with exp[-2 pi i f t_j + i pi n_j sgn(f)].

This script checks both statements numerically with the waveform generator used for the catalogs:
1. the frequency-domain waveform of bilby, transformed back with numpy.fft.irfft, is a chirp whose
   frequency increases towards the end of the segment (so bilby's convention is numpy's);
2. multiplying it by exp(+i pi/2) at positive frequencies gives A cos(Phi + pi/2), and exp(-i pi/2) gives
   the same series with the opposite sign.
Run in the environment used for the generation (bilby, lalsuite).
"""
import json
import sys

import numpy as np
from scipy.signal import hilbert

import bilby

FS, T = 2048, 16
wfg = bilby.gw.waveform_generator.WaveformGenerator(
    sampling_frequency=FS, duration=T, frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
    waveform_arguments=dict(waveform_approximant="IMRPhenomD", reference_frequency=20.0, minimum_frequency=20.0))
p = dict(mass_1=30.0, mass_2=30.0, a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
         luminosity_distance=1000.0, theta_jn=0.0, phase=0.3, psi=0.0, ra=0.0, dec=0.0, geocent_time=0.0)
hf = wfg.frequency_domain_strain(p)["plus"]
# bilby puts the merger at the start of the segment (it wraps around); move it 1 s before the end
f = wfg.frequency_array
hf = hf * np.exp(-2j * np.pi * f * (T - 1.0))
h1 = np.fft.irfft(hf, n=FS * T)
z = hilbert(h1)                                   # A exp(i Phi) for a signal with positive frequencies
t = np.arange(FS * T) / FS
sel = (t > T - 3.0) & (t < T - 1.05)              # the last two seconds of the inspiral
phase = np.unwrap(np.angle(z[sel]))
freq = np.gradient(phase, t[sel]) / (2 * np.pi)
chirps_forward = bool(np.median(freq[:200]) > 0 and np.median(freq[-200:]) > 1.5 * np.median(freq[:200]))
expected = (z * np.exp(0.5j * np.pi)).real        # A cos(Phi + pi/2)
plus = np.fft.irfft(hf * np.exp(+0.5j * np.pi), n=FS * T)
minus = np.fft.irfft(hf * np.exp(-0.5j * np.pi), n=FS * T)
norm = np.sqrt((expected[sel] ** 2).sum())
ov = lambda x: float((x[sel] * expected[sel]).sum() / (norm * np.sqrt((x[sel] ** 2).sum())))
res = {"bilby": bilby.__version__, "inverse_transform_gives_forward_chirp": chirps_forward,
       "frequency_start_hz": float(np.median(freq[:200])), "frequency_end_hz": float(np.median(freq[-200:])),
       "overlap_of_exp_plus_i_pi_over_2_with_A_cos_Phi_plus_pi_over_2": ov(plus),
       "overlap_of_exp_minus_i_pi_over_2_with_A_cos_Phi_plus_pi_over_2": ov(minus)}
print(json.dumps(res, indent=1))
if len(sys.argv) > 1:
    open(sys.argv[1], "w").write(json.dumps(res, indent=1))
