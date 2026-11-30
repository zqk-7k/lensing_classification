# Documentation of the first release (v2.2.2)

The files in this directory describe the first release of this repository (v2.2.2: single-detector input, SIS and
point-mass lenses with uniform priors) and are kept unchanged; they are part of the hash-verified archive of that
release (`release/zenodo/MANIFEST.json`).

The current analysis is documented in [../experiments/apjs_revision/v3/](../experiments/apjs_revision/v3/): the
protocol (`PROTOCOL_V3.md`) and the results (`results_uu/README.md`).

One statement of these files needs a correction that applies to all releases up to 3.0.0: the generator applied the
Morse phase factor of the lensed images with the sign that belongs to the other Fourier convention, so the type-II
images of those catalogs have the opposite overall sign (`PROTOCOL_V3.md`, Addendum 16).
