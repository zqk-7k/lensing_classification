# v3 protocol (fixed before any 0228 score was computed)

Committed before the 0228 manifests of the v3 roots were scored. Nothing below is tuned on 0228.

## Data (`generate_v3.py`, `ler_extra_draw.py`)

- Population: the `ler` draws of the v2 rerun (GWTC-3 Power Law + Peak masses, star-formation rate to
  z = 10, EPL + external-shear galaxy lenses) plus extra draws with the same settings and new seeds.
  *(The description in parentheses is wrong; the draws are unchanged. See the correction in Addendum 14.)*
  Detection is unchanged: every image needs network optimal S/N >= 8 above 20 Hz (ler, no spins);
  the two brightest detected images form the pair (image 1 brighter). Pairs whose images fall within
  one 128 s frame (|delay| < 128 s) are excluded and counted.
- Spins redrawn small and precessing (Beta(2, 6) magnitudes; 66 % near-aligned, 34 % isotropic tilts).
- Detectors: ET = three ET-D arms, waveforms and whitening from 5 Hz; O4 = H1, L1 (aLIGO O4 high)
  and V1 (AdV), from 20 Hz. IMRPhenomXPHM, reference frequency 20 Hz.
- Per event and detector: stream A (full band, 2048 Hz, 2 s around the merger) and stream B
  (< 64 Hz, 128 Hz, 64 s), aligned on the geocentric merger time.
- Storage: float16 whitened noiseless signals; Gaussian noise generated on demand. The 0228 catalog
  additionally stores its noisy data, so the test inputs are fixed on disk.
- Roles: ET 0228 = 5000 lensed systems and 10 000 unlensed events, 0222 = the rest (24 878 and 31 971);
  O4 sizes recorded in `generation_meta_v3.json`. 0222 is split 80/20 into training and validation.

## Models (`v3lib.py`) and recipe (`train_v3.py`)

| Variant | Role |
|---|---|
| `pi` | PI-ResNet v3: all detectors, streams A and B, pairwise interaction. **Primary model.** |
| `v2info` | same network and recipe, loudest detector, stream A only, band above 20 Hz: the information of the submitted setting |
| `early` | early-fusion time-domain CNN (Offermans-style class), same encoders, no pairwise interaction |
| `cqt` | CQT-DeiT v3: constant-Q images of both streams, detectors as RGB, ImageNet DeiT-tiny |
| `pi3A` | ablation, all detectors, stream A only (run if GPU time allows) |

Recipe for all: 40 000 steps of 128 pairs, fresh noise every step, +/-0.125 s jitter, sign flips,
signal-amplitude curriculum 2 -> 1 over the first 25 % of steps, AdamW with cosine decay (1e-4 / 1e-4;
the image model keeps the original CQT-DeiT 5e-5 / 5e-4), seed 42. The checkpoint with the best
validation AUC is the one evaluated.

## Evaluation (unchanged frozen analysis)

- `build_0228_pair_manifests.py` on the v3 root: 30/70 calibration/evaluation split of 0228 sources
  (seed 20260711), 100 000 background pairs per partition (70 % hard within source blocks, 30 % easy),
  10 source blocks.
- `infer_v3.py`: stored 0228 noisy data, evaluation offsets; order-dependent models scored in both
  orders and averaged.
- `analyze_0228_core.py` through `compare_v3.py`: thresholds from calibration background quantiles at
  P_f = 1e-2, 1e-3 (primary), 1e-4; efficiency on evaluation positives; source-block bootstrap.
- Primary comparisons, in order: `pi` vs `v2info` (gain from the added information), `pi` vs `cqt`
  (baseline with the same information), `pi` vs `early` (does the pairwise interaction matter).
- Reported regardless of outcome. Second seeds, O4, and the point-mass set follow the same protocol.

## Secondary statistic: time-delay prior (added before any 0228 score, same commit rule)

`combine_td.py`: s_td = logit + ln[p_L(dt) / p_U(dt)] with dt = |arrival-time difference| of the two
events. p_L is a Gaussian KDE in ln dt of the 0222 lensed pairs (bandwidth by Scott's rule);
p_U = 2 (T - dt) / T^2, the difference of two times uniform over the observing span T (taken from the
0222 event times). Thresholds again come from the 0228 calibration background only. This is the
time-delay information every lensing search uses (Haris et al. 2018; PO2.0); it is reported next to,
not instead of, the network alone.

## Addendum, 2026-11-08 02:15 server time (before any 0228 score was read)

ET inference of `cqt` has run, but no 0228 score, efficiency or comparison has been read or computed
from it. This addendum records decisions taken since the protocol commit:

- **Extra runs.** `pi3A` (stream A only, all detectors) and second seeds (43) of `pi` and `cqt` on ET.
  Their predictions are named `<variant>_s43_*`; comparisons `pi_s43` vs `cqt_s43`, `pi_s43` vs `cqt`,
  `pi` vs `cqt_s43`, `pi` vs `pi3A`. Time-delay versions of `pi`, `cqt`, `v2info`, `early`.
- **Point-mass set** (`generate_pm_v3.py`, ET): the 0228 SIS sources re-lensed by a point mass with the
  priors of the v2 robustness set (log-uniform 1e8 to 1e10 Msun; p(y) proportional to y on (0, 1]),
  accepted when both images have network S/N >= 8 from 20 Hz at their own arrival times and the delay
  is at least 128 s. Own manifests (`manifests_pm`, `--families SIS,PM`), scored by the galaxy-trained
  seed-42 models, comparisons `pi` vs `cqt`, `v2info`, `early` with `--family pm`.
- **Time-delay span.** `combine_td.py` takes T from all 0222 arrival times, including second images,
  which gives T = 1050 days (image 1 is the brighter image, so the delay is signed and second images
  lie up to a year before or after the one-year source window). Kept as committed: below 100 days,
  where nearly all lensed delays lie, it changes ln p_U by at most about 0.2 nats against T = 365 days.
- **Known property of the catalogs, recorded, not corrected.** `pair_rows` (shared with v2) places
  image 1 at the source time of the ler draw rather than at that image's own ler arrival time; the
  relative delay is exact. The antenna pattern is therefore evaluated at a shifted sidereal time, and
  the injected network S/N from 20 Hz scatters about the ler value (median ratio 1.00; 5 to 95 % range
  0.64 to 1.57 for image 1). 1.9 % of image 1 and 9.8 % of image 2 in the ET 0228 set lie below S/N 8
  from 20 Hz; the redrawn spins add a smaller scatter (unlensed: 0.92 to 1.09, 6.4 % below 8). These
  pairs stay in the evaluation set; efficiencies are therefore slightly conservative. Selection
  functions are reported against the injected S/N.

## Addendum 2, 2026-11-08 03:57 server time (before any 0228 score was read)

- **Detection definition, stated exactly.** ler/gwsnr detection is `pdet_type="boolean"` with
  `distribution_type="noncentral_chi2"`: one draw of the observed network S/N from a noncentral
  chi-square with 2 degrees of freedom per detector and non-centrality equal to the squared optimal
  S/N (IMRPhenomD, no spins, from 20 Hz), threshold 8, for each of the two images. Images with optimal
  S/N somewhat below 8 are therefore detected (ET 0228: 7.6 % of second images, O4: 20.7 %), as in a
  real search. The first protocol section's "network optimal S/N >= 8" is shorthand for this.
- **Image arrival time corrected.** The first addendum recorded that image 1 sat at the ler source time.
  `generate_v3.py --image-time arrival` (now the default) places it at its own ler arrival time, which is
  where ler evaluated its detectability; injected and ler S/N then agree to 0.86 to 1.12 (5 to 95 %),
  as for unlensed events. Consequences:
  - **O4** is regenerated in full with the corrected times and its training restarted (the first O4
    build, `data_v3_O4_srctime`, and its partial runs are set aside; no O4 0228 score was computed).
  - **ET**: the evaluation set is regenerated with the corrected times (`data_v3_ET2`: same systems,
    spins, magnifications, delays and noise seeds; unlensed events identical). The ET training set and
    all ET models are kept (training data placed at source times: 2 points more second images below
    S/N 8 than ler's own selection, a small widening of the training distribution). **The primary ET
    results are those on `data_v3_ET2`.** Scores on the first ET evaluation set (`work_v3_ET`) are
    reported as a sensitivity check only.
  - The ET point-mass set is unaffected (its acceptance used its own arrival times).

## Addendum 3, 2026-11-08 08:06 server time (before any O4 0228 score was read)

No O4 comparison has been run and no O4 0228 efficiency has been read (only the `cqt` predictions
exist). GPU 2 became free when the second ET PI-ResNet seed finished, so O4 gets the full set of
primary comparisons that ET has:

- **O4 `early`** (seed 42, same recipe), scored and compared as `pi` vs `early`. `chain_v3_O4.sh` had left
  it out only for lack of GPU time.
- **O4 time-delay versions** of `pi`, `cqt`, `v2info`, `early` with `combine_td.py` (T from the O4 0222
  arrival times), comparisons `pi_td` vs `cqt_td`, `v2info_td`, `early_td`, `pi`, as on ET.

## Addendum 4, 2026-11-08 08:35 server time (after the ET seed-43 scores were read)

Unlike the earlier addenda, these were decided **after** reading the ET scores of the second PI-ResNet
seed. They are sensitivity checks; the registered numbers stay primary.

- **Seed dependence at P_f = 1e-4.** The two PI-ResNet seeds agree at 1e-3 (36.8 and 35.7 %) but not at
  1e-4 (13.4 and 2.2 %): seed 43 scores a few background pairs above almost all lensed pairs, and the
  1e-4 threshold is the tenth-highest of 100 000 calibration background scores. Claims rest on
  P_f = 1e-3 (and 1e-2); 1e-4 numbers are reported with this caveat.
- **Logit rounding.** `infer_v3.py` scores under bf16 autocast, so the logits take about 2 000 distinct
  values over 205 000 pairs and ties at a threshold move efficiencies by up to about 1 point.
  `infer_v3.py --precision fp32` rescores every ET model (and the O4 models once trained) in full
  precision into `predictions_fp32/`, compared in `compare_fp32/` with the same analysis.
- **Time-delay version of the second seed** (`pi_s43_td`), compared with `pi_s43` and `cqt_td`.

## Addendum 5, 2026-11-08 11:48 server time (after the O4 time-delay scores were read)

**Defect in the registered time-delay statistic.** `combine_td.py` takes the observing span T from the
training-catalogue (0222) event times and clips dt to just below T before evaluating
p_U = 2 (T - dt) / T^2. A searched pair with dt > T therefore gets p_U close to 0 and the largest log
ratio of all (+13.0 nats at O4) instead of being treated as an ordinary unrelated pair. With image 1
at its own arrival time, lensed images arrive up to about a year after the one-year source window, so
the searched catalogue can span more than the training catalogue: at O4 T(0222) = 617 days, the 0228
events span 692 days, and 26 of the 204 000 manifest pairs (all background) have dt > T; they occupy
the top of the background ranking and set the P_f = 1e-4 threshold of every time-delay model. At ET,
T(0222) = 1050 days and no pair exceeds it (largest dt 708 days), so the registered ET time-delay
numbers are unaffected.

**Correction** (`combine_td.py --span-from 0228 --suffix tdc`): T is the span of the event times of the
searched catalogue itself, which a real search knows (its observing span) and which uses no labels;
every searched pair then has dt <= T. Applied to the registered bf16 scores of `pi`, `pi_s43`, `cqt`,
`v2info` and `early` on ET (`data_v3_ET2`) and O4, comparisons in `compare_tdc/` (`pi_tdc` vs `pi`,
`cqt_tdc`, `v2info_tdc`, `early_tdc`; `pi_s43_tdc` vs `cqt_tdc`). Both versions are reported; for O4 the
corrected one is the one the text relies on, flagged as a post-hoc correction.

## Addendum 6, 2026-11-26 (before any score of an unlensed-unlensed pair was computed)

Decided after the registered results were read; the registered numbers stay in `RESULTS_V3.md`
unchanged and the numbers below are reported next to them, whatever they are.

**Background of unlensed pairs.** In a catalog in which a fraction f of the events is lensed, the
unrelated pairs are unlensed-unlensed, lensed-unlensed and lensed-lensed in the proportion
(1 - f)^2 : 2 f (1 - f) : f^2; for f of order 1e-3 almost all of them are unlensed-unlensed. The
registered background (70 % lensed-lensed, 30 % lensed-unlensed) does not have that composition, and
lensed images differ from unlensed events in S/N. The background of the reported operating points
therefore becomes pairs of unlensed events:

- `build_uu_manifests.py`: the registered positives and the registered calibration/evaluation split
  of the unlensed events (the split file of the registered manifests), with 100 000 distinct unordered
  pairs of unlensed events per partition as background, drawn within ten blocks of unlensed events
  (seed 20261126). An unordered pair appears once.
- Scoring with the unchanged `infer_v3.py` (bf16, the registered setting) for every trained model of
  ET (`data_v3_ET2`) and O4, and the unchanged frozen analysis through `compare_v3.py`, with the
  registered comparisons (`pi` vs `v2info`, `cqt`, `early`; second seeds; `pi` vs `pi3A` at ET).
  Time-delay versions use T from the searched catalog (`combine_td.py --span-from 0228`, the corrected
  statistic of Addendum 5) for every model.
- **All pairs** (`score_all_pairs.py`, `analyze_all_pairs.py`; `pi`-type models only, whose score is a
  function of two per-event embeddings): every unlensed pair of the calibration partition sets the
  thresholds (ET 4.5 million pairs, O4 2.9 million) and every unlensed pair of the evaluation partition
  measures the achieved false-positive probability (ET 24.5 million, O4 15.7 million), in fp32.
  Thresholds at P_f = 1e-2, 1e-3 (primary), 1e-4 and 1e-5 from the calibration quantiles, as registered.
  Efficiency intervals: bootstrap over the ten source blocks of the positives, as registered. The same
  run scores every pair of unrelated lensed images and every lensed-unlensed pair, so that the
  false-positive probability at each threshold is reported per pair type.

What has been seen at this point: the registered scores of the mixed background, including its
lensed-unlensed part. No unlensed-unlensed pair has been scored by any model.

## Addendum 8, 2026-11-27 (before any of these runs was trained or scored)

Decided after the all-pairs results of Addendum 6 for the existing models were read (seeds 42 and 43
of `pi`, `v2info`, `pi3A` at ET; seeds 42 and 43 of `pi` and `v2info` at O4). Additional training runs
with the unchanged recipe (`chain_v3_seeds.sh`), each scored with `score_all_pairs.py` and
`analyze_all_pairs.py` against the unlensed-pair background, with and without the time delay:

- **Training seeds.** `pi` seeds 44 and 45 at ET and at O4, so that each configuration has four seeds.
  The spread over seeds is reported as it comes out (every seed, the mean and the range) at each
  operating point; no seed is dropped. Reason: at ET the two existing seeds differ by 6.5 points at
  P_f = 1e-3 against the unlensed-pair background (42.8 and 36.3 %), more than the bootstrap interval of
  either, and the validation AUC of every run was still rising at the last step.
- **Stream-A-only ablation at O4** (`pi3A`, seed 42), which so far existed at ET only.
- **Sign augmentation.** The registered recipe flips the sign of each event independently. For the two
  images of one source this changes their relative sign, which is the relative Morse factor of a
  type-I/type-III pair, so the trained network cannot use the relative sign of two images. `pi_sp`
  (ET, seed 42, `train_v3.py --sign-mode pair`) gives the two images of a lensed system one common
  random sign and keeps independent signs for unrelated events; everything else is unchanged. It is
  compared with `pi` seed 42 on identical pairs. Whichever is better, both are reported.

## Addendum 9, 2026-11-27 (before this run was trained or scored)

**ET training set with corrected image times.** Addendum 2 regenerated the ET evaluation set with
image 1 at its own arrival time but kept the ET training set, in which image 1 sits at the source
time. `data_v3_ET3` is the ET development catalog regenerated with `generate_v3.py --roles 0222
--image-time arrival` (same systems, spins and seeds). `pi_ct` (seed 42, registered recipe) is trained
on it and scored on the corrected evaluation set (`data_v3_ET2`) against the unlensed-pair background,
and compared with `pi` seed 42 on identical pairs. It measures what the uncorrected training times
cost or gain; if the difference exceeds the spread over training seeds (Addendum 8), every ET network
is to be retrained on `data_v3_ET3`.

## Addendum 7, 2026-11-27 (before any pair of this set was scored; committed after Addenda 8 and 9)

**Elliptical-NFW lens set** (`generate_enfw_v3.py`, ET). A second lens profile outside the training
set, next to the point-mass set of the first addendum: the 0228 sources of `data_v3_ET2` (BBH
parameters, spins, sky position, lens and source redshift) are lensed instead by an elliptical NFW
halo (lenstronomy `NFW_ELLIPSE_CSE`, single plane, flat LCDM with H0 = 70 and Om = 0.3).

- **Priors.** M200 log-uniform in 1e13 to 10^14.5 Msun (200 times the critical density at the lens
  redshift); concentration of Duffy et al. (2008), 5.71 (M200 / 2e12 h^-1 Msun)^-0.084 (1 + z)^-0.47,
  with 0.15 dex lognormal scatter; axis ratio uniform in [0.5, 1] with a uniform position angle. The
  halo parameters follow these priors and are not weighted by cross-section (as the mass of the
  point-mass set is not); the source position is uniform over the area enclosed by the radial or the
  tangential caustic of the halo, i.e. over the positions that give more than one image.
- **Images.** The lens equation is solved numerically; each image has its magnification, arrival time
  and type from the Hessian of the Fermat potential (minimum, saddle, maximum: Morse index 0, 1/2, 1).
  The pair is the two images of largest network S/N (image 1 the louder). A source position whose
  image set violates n_minima - n_saddles + n_maxima = 1 after a refined search is redrawn, and so is
  a halo whose critical curves the numerical search does not resolve; both are counted.
- **Acceptance.** Both images reach network optimal S/N >= 8 from 20 Hz at their own arrival times
  and 128 s <= |delay| <= 365 days; up to 40 halo draws per source. The draws rejected by each cut
  are counted in `generation_meta_nfw_v3.json`.
- **Scoring.** The galaxy-trained networks without retraining: seed-42 `pi`, `v2info`, `early`, `cqt`,
  and `pi_s43`. Own manifests (`manifests_nfw`, `--families SIS,NFW`: new split and pair seeds for
  the family, the split of the unlensed events unchanged). Background of unlensed-unlensed pairs as
  in Addendum 6: `build_uu_manifests.py --family NFW` (100 000 distinct pairs per partition, the same
  unlensed pairs as for the galaxy set), the unchanged `infer_v3.py` (bf16) and frozen analysis with
  the comparisons `pi` vs `cqt`, `early`, `v2info`; and the all-pairs analysis for `pi`, `pi_s43` and
  `v2info`. The time-delay statistic is not applied: its lensed-delay density is that of the galaxy
  development catalog.
- It is a robustness test of the galaxy-trained networks, not a target population. Its S/N,
  flux-ratio and delay distributions differ from those of the galaxy set and are reported with the
  efficiencies, whatever these are.

No pair of this set has been scored at this point.

## Addendum 10, 2026-11-27 (before any of these runs was trained or scored)

What has been read at this point: the unlensed-pair results of Addendum 6 for the existing models,
and the results of Addendum 7. The runs of Addendum 8 that have finished (`pi` seed 44 at ET, `pi3A`
at O4) have been scored on the server but their results have not been read; no network has been
trained on `data_v3_ET3`.

**All ET networks are retrained on the development catalog with corrected image times.** The ET
networks so far were trained on `data_v3_ET`, in which image 1 sits at the source time of the draw
(Addendum 2 regenerated the evaluation catalog only). Addendum 9 planned one run on the regenerated
development catalog `data_v3_ET3` and a retraining of the others only if it differed by more than the
seed spread. That rule is replaced: every ET network is retrained on `data_v3_ET3` whatever that one
run shows, so that the ET training and evaluation catalogs come from the same generation code, as
they already do at O4. `chain_v3_et3.sh`, unchanged recipe, results under `work_v3_ET3`:

- `pi` seeds 42, 43, 44, 45 (seed 42 is the run of Addendum 9); `early`, `cqt`, `v2info`, `pi3A`
  seed 42; `cqt` seed 43.
- Evaluation as in Addendum 6 on the unchanged ET evaluation catalog (`data_v3_ET2`), with the
  manifests of `work_v3_ET2`: all pairs for `pi`, `pi3A`, `v2info` (with and without the time delay);
  the 100 000-pair manifests and the frozen analysis for every model, with the comparisons `pi` vs
  `v2info`, `cqt`, `early`, `pi3A`, `pi_s43` vs `cqt_s43` and `cqt`, and the time-delay comparisons
  of Addendum 6.
- **These are the ET numbers that are reported.** For `pi` the efficiency at each operating point is
  given for every seed, with the mean and the range over the four seeds; no seed is dropped. Paired
  comparisons with the other networks use seed 42 of each, as registered, and are also given for the
  other `pi` seeds. The results of the networks trained on `data_v3_ET` (Addenda 6 to 8) stay in
  `results_uu/ET` as the record of what the uncorrected training times change.
- The `pi_sp` run of Addendum 8 on `data_v3_ET` is not trained; the comparison is made on the
  corrected catalog instead (next item). `pi` seed 45 on `data_v3_ET` was training when this was
  written and is finished and scored.

**Ablations on `data_v3_ET3`** (seed 42, each compared with `pi` seed 42 on identical pairs; both
sides are reported whichever is better):

- `pi_sp`: one common random sign for the two images of a lensed pair (`--sign-mode pair`).
- `pi_un`: a third of the training negatives are pairs of two unlensed events
  (`--unlensed-pair-fraction 0.3333`); the other two thirds keep the registered 70/30 rule. The
  registered recipe has no such pair although the reported background consists of them. The
  validation pairs that select the checkpoint are unchanged.
- `pi_x2`: 80 000 steps instead of 40 000 (the cosine schedule and the amplitude curriculum stretch
  with the number of steps). The validation AUC of the 40 000-step runs was still rising at the last
  step; this run measures what the shorter schedule leaves unused.

**Elliptical-NFW set at the S/N of the galaxy pairs.** The pairs of Addendum 7 are strongly magnified
(median magnifications 28 and 25): the fainter image has a median network S/N of 98, against 20 for
the galaxy pairs, so their efficiencies do not measure the response to the lens profile.
`make_nfw_snr_matched.py` multiplies both images of every NFW pair by one common factor such that
the fainter image has the network optimal S/N of the fainter image of the galaxy pair of the same
source (`data_v3_ET2m`). A common factor is a change of the luminosity distance at fixed
detector-frame parameters; flux ratio, delay, image types and waveforms stay those of the NFW pair,
and the noise is regenerated from the recorded seeds. Manifests are rebuilt with the unchanged
builder and seeds (the same pairs as in Addendum 7). Both NFW sets are scored by the retrained
networks (`pi` seeds 42 and 43, `v2info`, `early`, `cqt`): all pairs for the PI-type networks and the
frozen analysis on the 100 000-pair manifests for all, with the comparisons `pi` vs `cqt`, `early`,
`v2info`. The matched set is the reported measure of robustness to the lens profile; the unscaled
set is reported next to it. The S/N-binned comparison made after Addendum 7 is superseded by this.

**Unchanged from earlier addenda and repeated for the retrained networks:** the detection
reweighting of `pi` (with and without the time delay) and the staged-search model at fixed
efficiency, both with the scripts already committed.

## Addendum 11, 2026-11-27 (before any score with displaced windows was computed)

**Sensitivity to the merger time.** Training displaces the window of every event by a uniform random
offset of up to 0.125 s either way; evaluation uses the window aligned on the injected merger time.
`score_all_pairs.py --offset-jitter-seed 20261127` scores the evaluation catalog with the window of
every event displaced independently by an offset drawn as in training (tag `pi_jit`; `pi` seed 42 of
Addendum 10 at ET, `pi` seed 42 at O4). Thresholds are set on the displaced calibration pairs. The
efficiencies are reported next to those of the aligned windows. No network has been scored with
displaced windows at this point.

## Addendum 12, 2026-11-27 (after an independent review of the analysis code; before any retrained network of Addendum 10 was scored)

What has been seen: the results of Addenda 6 and 7 for the networks trained on `data_v3_ET` and for
O4, and the output of the two scripts below when they were tested on those existing scores. No
network of Addendum 10 has been scored.

**Intervals that include the uncertainty of the thresholds.** The registered intervals resample the
evaluation partition only; the thresholds are fixed numbers in them. Scoring the same lensed pairs
against the 100 000-pair manifests and against all pairs showed what that leaves out: at P_f = 1e-4
the two intervals do not overlap in 7 of 14 cases. From here on the quoted intervals also resample
the calibration background, independently of the evaluation blocks, and recompute the thresholds in
every replicate:

- all pairs: `analyze_all_pairs.py` writes `efficiency_ci_with_threshold` next to the registered
  `efficiency_ci` (pairs of calibration blocks b, c carry the product of the block multiplicities);
- manifests: `manifest_threshold_bootstrap.py`, for every model and for the paired differences (all
  models share the replicates).

The registered intervals stay in the result files. A reweighted run no longer writes a ROC file (the
file was the unweighted curve).

**Enlarged calibration background for the models scored pair by pair.** With 100 000 calibration
pairs the P_f = 1e-3 threshold rests on 100 pairs and the 1e-4 threshold on 10. `build_uu_manifests.py
--calibration-all` takes every within-block pair of calibration unlensed events as calibration
background (ET 448 500, O4 286 800; same blocks, same positives, the evaluation partition unchanged).
Every model is scored on these manifests (`finish_v3.sh`), and **the efficiencies of early fusion and
CQT-DeiT and all paired differences that are quoted come from them**, at P_f = 1e-2 and 1e-3. The
100 000-pair manifests of Addenda 6 and 10 are still scored and kept in the repository. For the
elliptical-NFW sets only the enlarged-calibration manifests are scored (this replaces the 100 000-pair
manifests named in Addendum 10 for those sets). For the PI-type networks the quoted efficiencies
remain the all-pairs ones.

**Staged-search model.** `cost_model/staged_search_fixed_efficiency.py` is revised: (i) its inputs
are read from the block `staged_search` of `cost_model_inputs.json`, each with the place in the
literature it was taken from (PO2.0 per pair 0.1, 1 and 10 CPU-seconds; joint parameter estimation
10 CPU-hours per pair; single-event parameter estimation half a CPU-hour); (ii) the fraction of
unrelated pairs that pass both PI-ResNet and PO2.0 is tabulated at both ends, independent false
positives and fully correlated ones; (iii) the fraction of lensed pairs PI-ResNet must keep is given
for independent misses (k = x) and for the worst case (k = 1 - e_B (1 - x)), and the overall
efficiency of the chain is bounded below by max(0, k + e_B - 1), not by k e_B as an earlier docstring
said; (iv) the false-positive probability of PI-ResNet at a kept fraction is read from its
evaluation ROC.

**Check made after the review.** The two lensed draws of `ler` that the catalogs pool were made after
seeding numpy with the same number. The stored catalogs were compared: no system of an evaluation
catalog occurs in the corresponding development catalog, no system occurs twice within a catalog,
and no single value of the primary mass, source redshift or lens redshift is shared between the two
(ET with `data_v3_ET` and `data_v3_ET3`, and O4; lensed and unlensed).

## Addendum 13, 2026-11-27 (descriptive analyses; written after the scores named below had been seen)

What has been seen: the all-pairs scores of the O4 networks (seeds 42 and 43) and of the first
retrained ET network (`pi`, seed 42, Addendum 10), and the output of the two scripts below on them.
These analyses describe a trained network; they are not comparisons between networks, and nothing in
Addenda 6 to 12 depends on them. They were not specified before scores were seen and are reported as
exploratory.

**Lensing selection function** (`selection_function.py`). The efficiency at the registered thresholds
(P_f = 1e-2 and 1e-3, with and without the time delay) in bins of the properties of the lensed pair:
network S/N of the fainter and of the louder image, detector-frame total mass, chirp mass and mass
ratio, time delay, the distance of the delay from a whole number of sidereal days (for delays above
one day), image types and number of images; and on three two-dimensional grids (fainter-image S/N
against total mass and against delay; the two detector-frame component masses). Bin edges are
quantiles of the calibration partition, the efficiencies are those of the final-evaluation partition,
and the intervals are Wilson intervals at the fixed threshold.

**Which unlensed pairs pass** (`background_anatomy.py`). For the pairs of final-evaluation unlensed
events, the fraction at or above each threshold in bins of the difference of the detector-frame chirp
masses of the two events, on a grid of their total masses and on a grid of their S/N.

**Export** (`export_results.py`, `export_v3.sh`). The small result files are copied into
`results_uu/`, with the per-pair scores of the lensed pairs (`<tag>_lensed_scores.csv`); the
efficiencies recomputed from those files must equal the stored ones.

## Addendum 14, 2026-11-27 (correction of the description of the population; no data or result changes)

The section "Data" above, `RESULTS_V3.md` and `../RESULTS_REVISION.md` describe the source population as
"GWTC-3 Power Law + Peak masses" with a merger rate that follows the star-formation rate. That
description was written from memory and is wrong. The draws themselves are as they always were:
the settings recorded by `ler` for these draws (`ler_params.json`) are the defaults of `ler` 1.0.2 for binary black holes: primary mass from the "broken power law + two peaks" model of the GWTC-4.0 population analysis (slopes 1.73 and 4.51 around a break at 35.6 Msun, peaks at 9.76 and 32.8 Msun, minimum 5.06 and maximum 300 Msun), mass ratio from a smoothed power law (index 1.17), and the merger-rate density fit of Ng et al. (2021), (1+z)^2.57 / [1 + ((1+z)/3.36)^5.83], to z = 10, with no separate delay-time distribution. The velocity-dispersion function is `ler`'s `velocity_dispersion_ewoud` (100 to 400 km/s), and lens parameters are drawn in proportion to the lensing cross-section. No source or lens prior was passed by the generation scripts.
The catalogs, the networks and every result are unaffected; only the description changes.


## Addendum 15, 2026-11-27 (before any score on the enlarged-calibration manifests was analysed)

What has been seen: as in Addendum 13. On the enlarged-calibration manifests of Addendum 12, bf16
scores had been computed in trial runs of `finish_v3.sh` for four O4 networks (`pi`, `pi_s43`, `pi3A`,
`v2info`) and for the retrained ET network `pi`; the frozen analysis has not been run on them and no
efficiency from them has been read. They are set aside on the server (`predictions_uu_cal_bf16`) and
are not used.

**One precision for all reported scores.** `infer_v3.py` scores under bf16 autocast unless told
otherwise (the registered setting), which rounds the logits to a few thousand distinct values and
creates ties at the thresholds (Addendum 4); the all-pairs scores are fp32. Addendum 12 makes the
enlarged-calibration manifests the source of the quoted efficiencies of early fusion and CQT-DeiT and
of all paired differences, so with the registered setting the paper would quote fp32 numbers for the
PI-type networks next to bf16 numbers for the comparisons. From here on the scores on the
enlarged-calibration manifests (galaxy and elliptical-NFW sets) are fp32 as well:

- PI-type networks (`pi`, `pi3A`, `v2info` and the `pi` variants): the manifest pairs are a subset of
  the pairs that `score_all_pairs.py` has scored in fp32, and their logits are taken from those files
  (`predictions_from_allpairs.py`) instead of being computed a second time.
- Early fusion and CQT-DeiT: `infer_v3.py --precision fp32`.
- `finish_v3.sh` does not analyse a directory of enlarged-calibration predictions that contains a
  file that is not fp32.
- The 100 000-pair manifests of Addenda 6 and 10 stay bf16, as registered, and are kept for the
  record; no quoted number comes from them.

Check of the look-up, made before it was used: for the O4 networks `pi` and `v2info`, the looked-up
logits were compared with those `infer_v3.py --precision fp32` had computed pair by pair on the
registered manifests (204 000 pairs each: lensed pairs, pairs of images of different sources, pairs of
an image and an unlensed event). The largest absolute difference is 7e-4 and the median 3e-5 (`pi`),
the size expected from different batching. For pairs of unlensed events, the looked-up logits of
`pi` and `pi3A` differ from the bf16 logits of the same 386 800 pairs by a median of 0.012 and at
most 0.20, the size of the bf16 rounding reported in Addendum 4.

`finish_v3.sh` also accepts `FINISH_ONLY="<tags>"`, which restricts a run of the script to the named
networks, so that it can be run for the networks that are finished while others are still training.
The benchmark files behind the timings of the cost model (`bench_v3.py`, 2026-11-08) are added to
`results_uu/bench/`.

## Addendum 16, 2026-11-27 (correction of the sign of the type-II images; written after the results named below had been seen)

What has been seen: as in Addendum 13, and the all-pairs results of the retrained ET network `pi`
(seed 42) and of the O4 networks `pi`, `pi_s43`, `pi3A`, `v2info` on the uncorrected catalogs.

**The error.** In geometrical optics image j is the unlensed signal multiplied by
|mu_j|^(1/2) exp[2 pi i f t_j - i pi n_j sgn(f)], with n_j = 0, 1/2, 1 for images of type I, II, III.
That expression (Dai & Venumadhav 2017; Ezquiaga et al. 2021) holds for the Fourier convention
h(f) = int h(t) exp(+2 pi i f t) dt. The waveforms of bilby and LALSuite use the other convention,
h(f) = int h(t) exp(-2 pi i f t) dt, in which both exponents change sign (as written by Ezquiaga, Hu &
Lo 2023, who follow the LALSuite conventions). `lensed_fd_model` (`../generate_strain_rev.py`) applied
exp[-i pi n_j sgn(f)] to bilby waveforms. For n_j = 1/2 the two factors differ by a sign, so every
type-II image was generated with the opposite overall sign; images of type I and III are the same
with either factor. `checks/morse_sign_check.py`, run with the generator's bilby, confirms both
statements (`results_uu/checks/morse_sign_check.json`): bilby's frequency-domain waveform transformed
back with numpy's inverse transform is a chirp of increasing frequency, and the factor exp(+i pi/2)
gives A cos(Phi + pi/2), the type-II image of A cos(Phi), with overlap +1.0, while exp(-i pi/2) gives
overlap -1.0. Every catalog generated so far carries the error, including those of the published
release v3.0.0.

**What it affects.**
- A single event with the opposite sign is a valid signal (the same source with its polarization
  angle rotated by pi/2). Unlensed events, pairs of unrelated events, all backgrounds and all
  thresholds are unaffected.
- The relative sign of the two images was wrong in every lensed pair with exactly one type-II image:
  4 663 of the 5 000 ET evaluation pairs, 3 664 of the 4 000 O4 evaluation pairs, 23 097 of 24 878 (ET)
  and 12 507 of 13 536 (O4) development pairs, and 4 029 of the 4 990 elliptical-NFW pairs.
- Training with an independent random sign for each event (every run except `--sign-mode pair`)
  draws from a distribution of pairs that is the same with either sign of the type-II images. The
  networks trained before the correction are therefore kept. Their checkpoint was selected on
  validation pairs with the uncorrected sign (validation applies no random sign).
- The efficiencies depend on the scores of the lensed pairs of the evaluation catalogs and are
  recomputed on corrected data for every network.
- `pi_sp` (one sign per lensed pair), the only run that can use the relative sign, had not been
  trained; it is trained on the corrected catalog.

**The correction.**
- `lensed_fd_model` now applies exp[+i pi n_j sgn(f)].
- The stored arrays were corrected in place with `fix_type2_sign.py` on 2026-11-27 (11:20 UTC):
  rows of type-II images, signal -> -signal, and noisy data -> data - 2 signal, which keeps the stored
  noise realization. Corrected: `data_v3_ET3/SIS_data_0222`, `data_v3_ET2/SIS_data_0228`,
  `data_v3_ET2/NFW_data_0228`, `data_v3_ET2m/NFW_data_0228`, `data_v3_O4/SIS_data_0222`,
  `data_v3_O4/SIS_data_0228`. Each directory holds a record `type2_sign_correction.json` with the
  numbers of rows and the checksums before and after; before changing anything the script checked
  that the rows of the arrays follow `pair_meta.csv` (correlation of the stored signal energy with
  the recorded S/N above 0.97, against 0.0 with the rows shifted by one).
- Not corrected: `data_v3_ET` (the first ET catalogs, with image 1 at the source time) and the
  point-mass sets, which are used only by results that are kept for the record and not reported.
- Every score computed before the correction was moved to `work_v3_*/before_sign_fix` on the server
  and is not used; all networks are scored again from the corrected catalogs. The result files of the
  first ET networks (`results_uu/ET`, `results_uu/ET_NFW`) remain those of the uncorrected catalogs.
- To be reported with the results: the efficiencies of the networks listed above before and after
  the correction, at the unchanged thresholds.

**The 100 000-pair manifests** of Addenda 6 and 10 are no longer scored by `finish_v3.sh`; no quoted
number comes from them (Addenda 12 and 15).

**A second training of early fusion** (seed 43) at ET (on `data_v3_ET3`) and at O4, with the unchanged
recipe: tag `early_s43`, compared with `pi`, `pi_s43` and `early` on the enlarged-calibration manifests
and reported next to seed 42. The comparison between PI-ResNet and early fusion carries the main
conclusion about the pairwise layer and so far rests on one training of early fusion, while PI-ResNet
trainings with different seeds differ by more than the statistical intervals. Neither run has been
trained.

## Addendum 17, 2026-11-27 (further descriptive analyses and sensitivity checks; designed after the results named in Addendum 16 had been seen)

These additions answer questions raised when the draft of the paper was read against the results of
the seed-42 networks on the uncorrected catalogs. Like those of Addendum 13 they describe the trained
networks or the cost model; none changes a registered comparison, and they are reported as
exploratory. None had been run on scores of the corrected catalogs when this was written.

- **Thresholds per range of mass** (`background_anatomy.py`, file `<tag>_mass_conditional.csv`). The
  efficiency and the false-positive probability both depend on the detector-frame mass, so the
  efficiency at one threshold for all pairs does not say whether heavy lensed pairs are recognized
  better or merely admitted more easily. The unlensed events are divided into five ranges of total
  mass with equal numbers of calibration events; in each range the threshold for P_f = 1e-2 and 1e-3
  is set on the calibration pairs whose two events lie in the range, and the efficiency of the
  final-evaluation lensed pairs of that total mass is given at that threshold and at the threshold of
  the whole background.
- **Sidereal offset at a given S/N** (`selection_function.py`). For delays above one sidereal day,
  the efficiency in bins of the distance of the delay from a whole number of sidereal days, within
  the quartiles and within the two halves of the S/N of the fainter image, with Wilson intervals; and
  the efficiency of the pairs that contain a type-III image (elliptical-NFW sets).
- **Selection on the whole band** (`analyze_all_pairs.py --detection-reweight --reweight-snr low`,
  tags `pi_detrw5`, `pi_tdc_detrw5`). The catalogs were selected on the S/N from 20 Hz, also at ET
  where the data start at 5 Hz. Every event is weighted by the ratio of its detection probability
  with the S/N of the injected waveform from the low-frequency limit of the data to that with the S/N
  used for the selection, and thresholds and efficiencies are recomputed. The weighted catalog cannot
  contain events that the selection from 20 Hz never admits, and the weights are broad; the effective
  numbers of events are reported with the result, which is an estimate of the direction and size of
  the effect and not a substitute for catalogs selected on the whole band.
- **Catalog summary** (`population_summary.py`): the share of the squared S/N inside the 2 s window
  of stream A, the leading-order duration of the signals from 20 Hz and from the low-frequency limit,
  the mean number of detected images per lensed system and the fraction of detected events that are
  lensed images, the unlensed events removed by the mass limit, the local merger-rate density of the
  draws.
- **Staged-search model** (`cost_model/staged_search_fixed_efficiency.py`): search C also with the
  time delay in the first stage; the three parts of the cost of search A; and A and C with
  single-event parameter estimation a hundred times more expensive (`pe_cost_sensitivity_factor`, an
  illustration, since the half hour taken from the PO2.0 test is for a fast sampler with an
  aligned-spin, dominant-mode waveform and search C saves none of that part).
- **Effect of the sign correction** (`export_results.py`, file `sign_correction_effect.json`): the
  comparison promised in Addendum 16.
- **Timings**: `bench_v3.py --precision fp32` on the GPU, since the scores are computed in fp32 and
  the GPU timings of 2026-11-08 were taken under bf16 autocast; the outputs of
  `checks/antenna_rotation_check.py` of 2026-11-26 are added to `results_uu/checks/`.

## Addendum 18, 2026-11-28 (more training seeds of two comparison networks at ET; before any of these runs was trained)

What has been seen: the results on the corrected catalogs of every network trained so far, that is,
at ET `pi` (seeds 42 to 45), `pi3A`, `v2info`, `early`, `cqt` (seeds 42 and 43), `pi_sp`, `pi_un`, and
at O4 all eight networks; not yet `pi_x2` and `early_s43`, which are still training.

At ET the four PI-ResNet trainings recover 32.8 to 42.0 % of the lensed pairs at P_f = 1e-3 (mean
38.6 %), early fusion (one training) 32.1 % and the stream-A-only network (one training) 32.6 %. The
spread between the PI-ResNet seeds is as large as the two differences that the paper interprets (the
pairwise layer against early fusion; the 64 s stream), so a single training of each comparison
network cannot support them. At O4 the seeds agree (17.5 to 19.9 %) and early fusion is far below
(7.8 %); nothing is added there beyond `early_s43` (Addendum 16).

Added at ET, unchanged recipe, on `data_v3_ET3`: early fusion with seeds 44 and 45 (`early_s44`,
`early_s45`) and the stream-A-only network with seeds 43, 44 and 45 (`pi3A_s43`, `pi3A_s44`,
`pi3A_s45`), so that PI-ResNet, early fusion and the stream-A-only network each have four trainings.
Reported for each: every training, the mean and the range, on the enlarged-calibration manifests
(early fusion) or on all pairs (stream A only), as for the other networks. The comparison between
networks is then made between the four trainings of each and not between single networks; the
paired differences of seed 42 stay in the result files. Whatever the additional trainings show is
reported.

## Addendum 19, 2026-11-28 (window offsets of the size of a timing error; before this was scored)

What has been seen: the result of the check of Addendum 11 on the corrected catalogs. With the
windows of every event displaced by up to 0.125 s either way, the range used in training, the
efficiency of `pi` at P_f = 1e-3 is 38.7 % instead of 42.0 % at ET and 18.2 % instead of 18.6 % at O4.
That range is about a hundred times the timing uncertainty of a detected signal, so the check does
not say what an error of realistic size does. `score_all_pairs.py --offset-jitter-seed 20261128
--offset-jitter-units 1` displaces every window by -1, 0 or +1 steps of 1/128 s (7.8 ms, the
resolution of stream B) with equal probability (tag `pi_jit1`; `pi` seed 42 at ET and at O4);
thresholds are set on the displaced calibration pairs, as in Addendum 11. Both checks are reported.

## Addendum 20, 2026-11-30 (two descriptive analyses; designed after all results had been seen)

What has been seen: every result of the runs listed in Addenda 10 to 19, on the corrected catalogs.

- **Thresholds among pairs of similar chirp mass** (`chirp_mass_window.py`). The unlensed pairs that pass
  the thresholds are pairs of nearly equal detector-frame chirp mass (Addendum 13), and Addendum 17 set
  thresholds within five ranges of total mass, which is a coarse definition of "similar mass". Here the
  background is restricted to the pairs of unlensed events with |ln(Mc_i / Mc_j)| below 0.02, 0.05, 0.1 and
  0.2 (catalog values): the threshold for P_f = 1e-2 and 1e-3 is the quantile of the calibration pairs
  inside the window, and the efficiency is that of all final-evaluation lensed pairs at this threshold;
  the fraction of final-evaluation pairs inside the window at or above it is written as a check. For the
  four `pi` trainings at ET and O4, network alone and with the time delay. This measures what the
  network adds for a search that already compares only events of similar chirp mass, under the
  assumption that the chirp masses are known exactly; measurement errors of the chirp mass are not
  simulated.
- **Mean of the four trainings** (`average_scores.py`, tag `pi_mean`). The logits of the four `pi`
  trainings are averaged pair by pair and analysed with `analyze_all_pairs.py` like the scores of one
  network, with and without the time delay, at ET and O4. Reason: the trainings differ at ET, and a
  search could use several of them together.

Both use only scores that already exist; no network is trained or scored again.

## Addendum 21, 2026-11-30 (means of trainings on the common set of pairs; written after the result named below had been seen)

What has been seen: as in Addendum 20, and the ET result of the mean of the four `pi` trainings against
all pairs of unlensed events (52.6 % at P_f = 1e-3, against 32.8 to 42.0 % for the single trainings).

Since the mean of several trainings is much more efficient than a single training at ET, the comparison
between networks is also made between such means, so that it is not a comparison of an averaged network
with single ones. On the common set of pairs (`average_predictions.py`, then
`manifest_threshold_bootstrap.py` as for single networks, with and without the time delay):

- ET: `pi_mean`, `early_mean`, `pi3A_mean`, each the mean of the logits of its four trainings (seeds 42 to
  45); differences `pi_mean - early_mean` and `pi_mean - pi3A_mean`.
- O4: `pi_mean` (four trainings) and `early_mean` (the two trainings that exist); difference
  `pi_mean - early_mean`.

Early fusion is scored in both orders of a pair and the two logits are averaged, as before; the mean over
trainings is taken of these. Results go to `threshold_bootstrap_uu_cal_means.json`. These are exploratory
results and are reported as such.
