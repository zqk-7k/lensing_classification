# Pairwise identification of strongly lensed gravitational-wave candidates from strain

Code, result files and the record of the analysis for the paper "A Physically Characterized Time-Domain
Ranking Statistic for Pairwise Identification of Strongly Lensed Gravitational-Wave Candidates".

**PI-ResNet** is a neural network that takes the whitened strain of two detected binary-black-hole events, in
all detectors, and returns a score for the hypothesis that the two are images of one strongly lensed source.
Each event is encoded separately and a pair is scored from the two encodings, so a catalog of N events needs N
encodings and N(N-1)/2 evaluations of a small network. This repository measures what such a statistic does on
simulated populations in Gaussian noise. It is not a search pipeline and it has not been run on detector data.

[中文说明](README.zh-CN.md)

## Current analysis

Everything the paper reports is in [experiments/apjs_revision/v3/](experiments/apjs_revision/v3/):

| Path | Content |
|---|---|
| [PROTOCOL_V3.md](experiments/apjs_revision/v3/PROTOCOL_V3.md) | dated record of what was decided before and after scores were seen, including two corrections of the simulation (arrival time of the first image, Addendum 10; sign of the type-II images, Addendum 16) |
| [results_uu/](experiments/apjs_revision/v3/results_uu/) | the result files; [results_uu/README.md](experiments/apjs_revision/v3/results_uu/README.md) holds the tables of results written from them |
| `make_paper_figures.py`, `make_paper_numbers.py` | every figure and every number of the paper, from the result files |
| [cost_model/](experiments/apjs_revision/v3/cost_model/) | cost of three staged searches under a common requirement |
| [checks/](experiments/apjs_revision/v3/checks/) | numerical checks: sign convention of the image phase, detector response over the duration of a signal, recomputation of the operating points with separate code |
| `results_uu/paper_numbers.json` | every number of the paper with the result file and the field it is read from |

**Simulation.** Binary black holes and galaxy lenses are drawn with `ler` 1.0.2 with its default models (primary
mass: the broken power law with two peaks of the GWTC-4.0 population analysis; merger-rate density of Ng et al.
2021 to z = 10; elliptical power-law lenses with external shear). An event is detected when its observed network
S/N from 20 Hz exceeds 8, and a lensed system when two of its images are. Signals are IMRPhenomXPHM in Gaussian
noise at the sensitivity of O4 (LIGO Hanford, LIGO Livingston, Virgo; data from 20 Hz) and of the Einstein
Telescope (three ET-D interferometers; data from 5 Hz). The network sees every detector in two streams: the last
2 s at 2048 Hz, and 64 s below 64 Hz.

**Results.** Efficiency in percent at a false-positive probability of 1e-3 per pair of unlensed events; mean and
range of four trainings with different seeds.

| | ET | O4 |
|---|---|---|
| PI-ResNet | 38.6 (32.8 to 42.0) | 19.0 (17.5 to 19.9) |
| PI-ResNet with the time delay | 49.2 (43.7 to 51.7) | 61.0 (60.7 to 61.1) |
| Mean of the logits of the four trainings, used as one statistic | 52.6 [51.6, 53.9] | 20.8 [20.0, 21.7] |
| PI-ResNet against unlensed pairs whose chirp masses agree within 10 % | 15.1 (11.9 to 19.9) | 8.1 (6.9 to 9.2) |

On the common set of pairs, mean over the trainings of each network (number of trainings in parentheses):

| | ET | O4 |
|---|---|---|
| PI-ResNet | 39.6 (4) | 19.1 (4) |
| Stream A only (no 64 s stream) | 32.6 (4) | 20.1 (1) |
| Early fusion (the two events processed jointly) | 33.2 (4) | 8.3 (2) |
| CQT-DeiT (time-frequency images) | 13.9 (2) | 12.4 (1) |
| Reduced input (one detector, 2 s, from 20 Hz) | 13.8 (1) | 11.6 (1) |

Mean of the logits of the trainings of a network, used as one statistic (same pairs):

| | ET | O4 |
|---|---|---|
| PI-ResNet | 53.6 [52.4, 55.2] | 21.0 [20.1, 22.4] |
| Early fusion | 56.1 [54.3, 57.3] | 8.6 [7.8, 9.4] |
| Stream A only | 36.0 [34.1, 37.5] | not computed (one training) |

At O4 PI-ResNet is more than twice as efficient as early fusion. At ET the two are comparable in efficiency, and
what distinguishes PI-ResNet is its cost: early fusion must process every pair in full. The 64 s stream raises
the efficiency at ET and makes no difference at O4.

What to keep in mind when using these numbers:

- At ET, trainings with different seeds differ by more than the statistical uncertainty of one evaluation, and
  the standard trainings are not converged (a run of twice the length is more efficient).
- The false positives are pairs of unlensed events of nearly equal chirp mass. A search that already compares only
  events of similar chirp mass should expect the efficiencies of the last row of the first table, not those of
  the first row.
- The ET catalogs contain the events detectable from the signal above 20 Hz. Reweighted to a selection on the
  full band, the efficiency of the seed-42 network at ET is 31.4 instead of 42.0 percent.
- At the false-positive probabilities that a catalog search needs, the posterior-based statistic PO2.0 is more
  efficient. PI-ResNet needs no posteriors: the pairs of 1e5 events are scored in 1.8 CPU-days.
- Gaussian noise only; lensed pairs closer than 128 s and systems above 800 solar masses (detector frame) are
  excluded.

**Archived releases.** This analysis corresponds to version 4.0.0 of two Zenodo records. Software, trained networks and scores:
concept DOI [10.5281/zenodo.21311077](https://doi.org/10.5281/zenodo.21311077) (MIT license). Simulated strain
catalogs: concept DOI [10.5281/zenodo.24049602](https://doi.org/10.5281/zenodo.24049602) (CC BY 4.0). In the
catalogs of version 3.0.0 and earlier, the type-II lensed images have the opposite overall sign
(PROTOCOL_V3.md, Addendum 16); do not use them.

The sections below document the first release (v2.2.2: single-detector input, SIS and point-mass lenses with
uniform priors), which is kept for the record. Its statistical analysis reruns from the stored predictions in
`results/`; its strain catalogs were made with server-side generators that are not in this repository (see
`docs/ARTIFACTS.md`).

## Main results of the first release (v2.2.2)

All headline values use an independently generated held-out catalog, a calibration
partition that is separate from final evaluation, and source-block uncertainty
estimation. At the preregistered primary operating point of per-pair false-positive
probability (FPP) $10^{-3}$, PI-ResNet reaches efficiencies of 53.5% (SIS) and
22.7% (point-mass), exceeding CQT--DeiT by 15.8 and 13.5 percentage points,
respectively. The complete tables, confidence intervals, tail behavior, selection
functions, transfer tests, and diagnostic null results are documented in
[docs/RESULTS.md](docs/RESULTS.md).

The $10^{-4}$ tail is reported without concealment: PI-ResNet is worse than the
baseline for SIS at that operating point. The repository therefore treats
$10^{-3}$ as primary and the more extreme tail as a resolution/calibration
diagnostic.

## Repository layout

```text
src/
  classifier/          PI-ResNet model and pair dataset
  cqt_deit/            CQT--DeiT comparison model
  generation/          simulated catalog generation programs
experiments/
  reproducibility/     locked split, inference, statistics, and figure scripts
results/
  core/                primary tables, figures, and unified predictions
  figures/manuscript/  manuscript figure set, regenerable from released scores
  predictions/         model-specific per-pair scores
  transfer/            cross-lens-family transfer results
  diagnostics/         controlled physical/model diagnostics
  benchmarks/          measured throughput
  training/            compact training records (not model weights)
docs/                   methods, result index, limitations, and audit trail
  BASELINE_CONFIG.md   complete CQT--DeiT baseline configuration
release/zenodo/         archival-release manifest tools
```

Large input catalogs, CQT caches, pretrained weights, and trained checkpoints are
not stored in Git. Their expected locations and integrity records are described in
[docs/ARTIFACTS.md](docs/ARTIFACTS.md). Compact prediction files and all data needed
to reproduce the reported statistical analysis are retained in `results/`.

## Environment

Python 3.10 or later is recommended. Install the declared dependencies in a clean
environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place catalogs under `data/`, or pass an explicit `--data-root`. GPU inference and
training require a CUDA-enabled PyTorch installation.

## Reproduce the analysis

The public result tables and figures can be regenerated from the frozen prediction
files without model checkpoints:

```bash
python experiments/reproducibility/analyze_0228_core.py
python experiments/reproducibility/analyze_snr_matching_uncertainty.py
python experiments/reproducibility/make_core_figures.py
python experiments/reproducibility/analyze_cross_lens_transfer.py
```

For the full path from catalog audit through inference, see
[experiments/reproducibility/README.md](experiments/reproducibility/README.md).
The statistical rules were frozen before held-out scores were inspected; the
protocol is preserved in [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md).

## Scientific scope

The current evidence is limited to simulated, stationary Gaussian noise; the
training prior uses $y\in[0.01,0.3]$; inputs are peak aligned; and the study does
not validate glitches or a catalog-level false-alarm rate. See
[docs/LIMITATIONS.md](docs/LIMITATIONS.md) before reusing the scores operationally.

## Citation and archival release

The releases are archived on Zenodo under the concept DOI
[10.5281/zenodo.21311077](https://doi.org/10.5281/zenodo.21311077), which always
resolves to the latest version (MIT license; version 3.0.0 also carries the complete v2.2.2 archive).
Version v2.2.2 contains the four trained network checkpoints, the sixteen additional
instances of the variability study, the pinned DeiT initialization weights, the five CQT
caches, and all derived result files: **399 hash-verified payload files**. The
authoritative inventory --- every path, size and checksum, and the payload total ---
is `release/zenodo/MANIFEST.json`, itself covered by `MANIFEST.sha256`.

Two classes of number are deliberately absent from this file. The payload total, because
repeating a figure that `MANIFEST.json` already fixes only creates a second place for it
to go stale. And the compressed archive's size and SHA-256, because this file is inside
that archive: writing the archive's own checksum into it changes the archive and
invalidates the value. Those live in the `.sha256` sidecar beside the archive, in
`release/zenodo/RELEASE_NOTES.md`, and in the Zenodo file listing.

When citing, please cite both the Zenodo record and the repository commit used in
your analysis. The archival tooling that builds and verifies the bundle is under
`release/zenodo/`.
