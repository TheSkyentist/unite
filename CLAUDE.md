# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**unite** — Unified liNe Integration Turbo Engine. A Python package for fast, efficient Bayesian inference of emission lines from multiple spectra simultaneously, built on JAX, NumPyro, and Astropy. Originally designed for JWST/NIRSpec spectra but extensible to other instruments.

## Git Conventions

- Never include `Co-authored-by: Claude` or any similar AI co-authorship line in commit messages.

## Commands

This project uses [Pixi](https://pixi.sh/) for environment and task management.

```bash
pixi run format       # Format code with ruff
pixi run lint         # Check code with ruff
pixi run lint-fix     # Auto-fix linting issues
pixi run -e test-py312 test  # Run pytest (test task is ambiguous; pick any of test-py312/313/314)
pixi run test-cov     # Run tests with coverage report
pixi run test-lowest  # Test against lowest compatible dependency versions
pixi run docs         # Build Sphinx documentation
pixi run docs-clean   # Build docs from scratch (clean build directory first)
pixi run build        # Build sdist + wheel
pixi run type-check   # Run ty for type checking
```

To run a single test file or specific test:

```bash
pixi run -e test-py312 test -- tests/test_instrument_base.py
pixi run -e test-py312 test -- tests/test_instrument_nirspec.py::test_function_name
```

## Architecture

### User Workflow

1. **Line configuration** — create `LineConfiguration` with lines, multiplets, shared kinematics (`Redshift`/`FWHM` tokens), priors, and profile shapes
2. **Continuum configuration** — auto-generate from line config (pad + merge) or specify regions manually; attach functional form per region
3. **Serialization** — save/load config to human-readable YAML; user can edit offline
4. **Spectrum loading** — create spectrum objects, wrap in `Spectra` collection; automatic coverage filtering drops unconstrained lines/regions
5. **Model building** — `ModelBuilder.build()` returns `(model_fn, model_args)` for the user to run with their own numpyro sampler (NUTS, NS, SVI, etc.); or call `ModelBuilder.fit()` as a NUTS convenience wrapper that returns `(samples, model_args)`. Coverage filtering happens **only** during the first `Spectra.prepare()`: if the spectra are unprepared, `ModelBuilder` requires a `line_config` and prepares (filters) with it. If the spectra are already prepared, `line_config`/`continuum_config` are handled independently — each is used **verbatim** when passed (no re-filtering; caller owns coverage correctness) and falls back to the stored prepared config when `None`. To re-filter (e.g. with a different `drop_empty_regions`), call `Spectra.prepare()` again before building.
6. **Result extraction** — `evaluate_model`, `make_parameter_table`, `make_spectra_tables`, `make_hdul`; pass `percentiles=[0.16, 0.5, 0.84]` to get summary statistics instead of all samples

### Module Map

#### Core Modules

**`unite/config.py`** — Top-level `Configuration` container; serializes a complete line + continuum + instrument config to/from YAML.

**`unite/model.py`** — `ModelBuilder` assembles line/continuum configurations and spectra into a numpyro model. `build()` returns `(model_fn, model_args)` and accepts `integration_mode` (`'analytic'` or `'convolution'`) to select how line profiles are integrated over pixels. Absorber geometry is controlled by per-component `zorder` integers set at config time (on `add_line()` and `ContinuumConfiguration`), not at build time. `build()` derives `cont_applies` (shape `(n_groups, n_lines)`: which tau lines attenuate each continuum zorder group) and `cont_group_matrix` (`(n_groups, n_regions)`, regions sharing an effective zorder form one group) from the line and continuum zorders. `fit()` is a convenience NUTS wrapper returning `(samples, model_args)`; it applies `ModelArgs.init_values` via `init_to_value` when any prior sets `init` (an explicit `init_strategy=` wins; otherwise NumPyro's default `init_to_uniform`). `build()` validates each `init` against its resolved bounds (`_validate_init_values`). Handles parameter sharing matrices, priors, topological sorting, and the emission/absorption split (tau is kept separate from flux_scale throughout). When a disperser's `RScale` and `PixOffset` are both literal `Fixed` (the default; `_static_calibration`), the model and `evaluate_model` compute the edges, widths, per-edge LSF, fine grid and LSF sigma under `jax.ensure_compile_time_eval()` so they are constants rather than per-call work; in convolution mode this is what makes the kernel constant. Under `jit` every `jnp` call is staged, so anything meant to be static must be computed with NumPy or inside that context.

**`unite/_mass.py`** — Private module deriving NUTS mass-matrix blocks from the configuration (`mass_blocks`, exposed as `ModelArgs.mass_blocks`). A union-find over free sample sites merges, in order: dependent priors (always), continuum-region params, each line's flux/tau with its z/width/shape/cf params, lines with the continuum regions containing them, and one disperser's calibration params; merges that would exceed `max_block_size` (16) are skipped. Returns sorted tuples (size >= 2) for NumPyro's `dense_mass`; everything else is diagonal. `ModelBuilder.fit(mass_matrix=)` takes `'blocks'` (default; warns and falls back to `'dense'` on failure), `'dense'`, `'diag'`, or a list of site-name groups. Structure only; initial mass values are not seeded.

**`unite/prior.py`** — `Prior` ABC with implementations (`Uniform`, `TruncatedNormal`, `Fixed`, etc.); `Parameter` base class; `topological_sort` for dependency ordering. `Uniform`/`TruncatedNormal` take an opt-in keyword-only `init` (starting value, strictly inside the bounds; serialized only when set; `Fixed` cannot have one). No defaults are set: unset means NumPyro's default initialization. All chains share an explicit `init`, so it trades R-hat sensitivity for stability.

**`unite/compute.py`** — `SpectrumPrediction` dataclass and `evaluate_model` for computing model predictions from posterior samples. For emission lines, `pred.lines[label]` is the exact flux contribution (positive). For absorption lines, `pred.lines[label]` is the flux _removed_ by that absorber: `total - total_without_j` (negative). Both analytic and convolution paths use `compose_leave_one_out` from `_compose.py` for uniform decomposition. `evaluate_intrinsic(samples, args, wavelength, flux_unit=None)` evaluates the exact intrinsic model (zero LSF, pointwise, no `RScale`/`PixOffset`/`FluxScale`) on an arbitrary wavelength `Quantity` grid and returns a single `SpectrumPrediction`; it is independent of `integration_mode`.

**`unite/_lsf.py`** — Private module for the convolution-mode LSF. `_lsf_convolve` is the banded spatially-varying Gaussian convolution on the fine grid (used by the likelihood when the kernel is traced). `_convolve_to_pixels` is the single entry point used by `model.py`, `_overlap.py` and `compute.py` and returns the convolved, pixel-averaged model: when the fine grid and LSF sigma are concrete at trace time it builds a constant pixel-averaged kernel once (`_pixel_kernel`, cached on `ModelArgs._conv_kernels` keyed by `(spectrum index, order)`) and applies it as a short weighted sum (`_apply_pixel_kernel`, no exponentials per evaluation); with a traced kernel it uses `_lsf_convolve` for one component and `_lsf_convolve_components` (offset loop, kernel never materialised, forward-only use) for a stack. `_convolve_stacks_to_pixels` does the same for several stacks.

**`unite/_overlap.py`** — Private module for higher-order grating overlap, shared by `model.py` and `compute.py` so predictions equal the fitted model. `OverlapWindow` is a static per-spectrum, per-order evaluation window (kept-pixel range where `r_m` can be non-zero, widened by `pix_offset_margin` = `ceil(max |PixOffset bound|) + 1` pixels, or the full spectrum when the prior is unbounded/dependent; interval range; per-order static region mask from the **unshifted** `edges / m`; in convolution mode also a range widened by the kernel reach and a fine-grid region mask). `build_windows`/`with_convolution` run in `ModelBuilder.build()`; `analytic_source`, `ratio_at_pixels` and `convolved_term` evaluate an order on the offset-corrected grid; `build_warnings` produces the build-time coverage warnings.

**`unite/_compose.py`** — Private module with pure JAX composition functions shared by `model.py` and `evaluate.py`. `compose_from_profiles` combines pre-evaluated emission profiles, absorption profiles, and continuum into a total model using per-component effective transmissions derived from `applies_matrix` (shape `(n_lines, n_lines)`, precomputed from line zorders) and `cont_applies` (shape `(n_groups, n_lines)`, which tau lines attenuate each continuum zorder group; 1-D is accepted as a single group, and `continuum` is `(n_groups, n_points)`). `compose_leave_one_out` additionally computes exact per-line contributions: emission lines return their intrinsic (un-attenuated) flux profile; absorption lines return `total - total_without_j` (negative). Both group components by the set of absorbers in front of them (`_attenuation_classes`, resolved in NumPy from the static zorder structure): one transmission curve is computed per distinct set (usually one or two) instead of one per line, and an absorber's leave-one-out delta is `-expm1(depth_j) * sum(attenuated flux of the classes it covers)`. The dense per-line form remains as the fallback when the structure arrays are traced.

**`unite/results.py`** — `make_parameter_table`, `make_spectra_tables`, `make_hdul` for structured result extraction. Spectra with higher-order overlap get one `overlap_{m}` column per order. All accept an optional `percentiles` array (values in 0–1) to return summary statistics instead of all posterior samples. REST equivalent widths are computed for both emission lines (analytical: `F / (C * (1+z))`) and absorption lines (numerical integration of the absorbed flux profile on the finest covering pixel grid).

**`unite/_utils.py`** — Constants (e.g., `C_KMS`) and wavelength/flux conversion utilities.

#### Line Fitting Subsystem

**`unite/line/config.py`** — `LineConfiguration`: main container for line specs (emission and absorption). Token classes: `Redshift`, `FWHM`, `LineShape`, `Flux`, `Tau`, `CoveringFraction` — shared tokens across lines produce a single model parameter. `Flux` is for emission lines, `Tau` (dimensionless optical depth) is for absorption lines. Whether a line is emission or absorption is determined by the token: pass `tau=Tau()` for absorption, otherwise defaults to `Flux()`. Any profile shape can be used for either emission or absorption. Passing both `flux` and `tau` raises `TypeError`. `CoveringFraction` (optional `covering_fraction=` on `add_line`, tau lines only; site prefix `cf_`, default prior `Fixed(1.0)`) gives an absorber transmission `1 - cf*(1 - exp(-tau*phi))`; omitting it creates no parameter. `ConfigMatrices` carries `cover_names`, `cover_matrix` and a static `has_cover` flag (False when every cf is a literal `Fixed(1.0)`), so the transform is compiled out via `cover_per_line=None` in the compose functions. Each line carries a `zorder: int` (default 0 for emission, 1 for tau) set via `add_line(..., zorder=)`. `ConfigMatrices` includes `line_zorders` (shape `(n_lines,)`), `applies_matrix` (shape `(n_lines, n_lines)` bool — True when tau line k is in front of component j), and `is_tau` alongside the existing flux/redshift/fwhm matrices.

**`unite/line/library.py`** — `Profile` ABC plus concrete profiles: `Gaussian`, `Cauchy`, `PseudoVoigt`, `Laplace`, `SEMG`, `GaussHermite`, `SplitNormal`, `SkewNormal`, `BoxGauss`, `SkewVoigt`, `GaussianSplitLaplace`. All profiles can be used for both emission and absorption lines — the distinction is made at the configuration level, not the profile level. Each declares required parameters via `param_names()` and provides `integrate_branch()` / `evaluate_branch()` for dispatch. `integrate_branch()` has signature `(edges, lsf_fwhm, center, p0, p1, p2) -> cumulative_at_edges` where the LSF is **per-edge** (length-E array shared across all lines of a spectrum); `jnp.diff` then masking via the spectrum's `keep_mask` recovers per-pixel integrals. Analytic-CDF profiles override `integrate_branch` directly; `SkewVoigt` falls back to a cumsum-midpoint construction via `evaluate_skewVoigt`.

**`unite/line/compute.py`** — Vmapped dispatch functions for line profile computation: `evaluate_lines` (pointwise evaluation at arbitrary wavelengths, used by the convolution-mode fine-grid path) and `integrate_lines` (cumulative-at-edges integration used by the analytic path). The module-level versions dispatch via `lax.switch` keyed on `Profile.code`; under `vmap` that evaluates every branch for every line, so the model does not use them directly. `make_grouped_dispatch(profile_codes)` builds per-config drop-in replacements (same signatures; the trailing `code` argument is ignored) that group lines by profile at build time and vmap each kernel over only its own lines. `ModelBuilder.build()` stores these on `ModelArgs` (`_integrate_fn`, `_evaluate_fn`, `_evaluate_at_centers_fn`); the `switch` versions remain as the reference and fallback. `integrate_lines` is vmapped with `in_axes=(None, 0, None, 0, 0, 0, 0)`: the edges array and the per-edge LSF array are shared across lines (broadcast None), the per-line scalars are mapped.

**`unite/line/functions.py`** — JAX-jitted integration kernels (`integrate_gaussian`, `integrate_voigt`, `integrate_gaussHermite`, etc.) and pointwise evaluation kernels. Each integrate kernel takes `(edges, lsf_fwhm_at_edges, center, *params)` and returns a length-E cumulative array (CDF at each edge for analytic profiles; cumulative midpoint-rule sum for `SkewVoigt`). The LSF is combined per-edge with the intrinsic Gaussian widths inside each kernel. Evaluation kernels are used by convolution mode (pointwise on the fine sub-pixel grid) and by `integrate_skewVoigt` for the midpoint fallback.

#### Continuum Modeling Subsystem

**`unite/continuum/config.py`** — `ContinuumConfiguration` managing `ContinuumRegion` objects (each region may set its own `zorder`; `None` inherits the config-level `zorder`, see `region_zorders`; overlapping regions with different zorders are attenuated separately and summed); auto-generation from line configs (padding + merging). Token classes: `Scale`, `NormWavelength`, `ContShape`.

**`unite/continuum/library.py`** — `ContinuumForm` ABC and implementations: `Linear`, `PowerLaw`, `Polynomial`, `Bernstein`, `BSpline`, `Chebyshev`, `Blackbody`, `AttenuatedBlackbody`, `ModifiedBlackbody`, `Template`. `evaluate()` takes `(wavelength, …, lsf_fwhm_pointwise, z_sys, wl_unit)` and returns pointwise values. `integrate()` takes `(edges, …, lsf_fwhm, z_sys, wl_unit)` and returns a length-E **cumulative** array; the caller does `diff / widths` and masks via the spectrum's `keep_mask` to recover the per-pixel average. `lsf_fwhm` is a scalar per region, or — for forms with `supports_interval_lsf = True` (`Polynomial`, `Chebyshev`, `Legendre`, `Bernstein`) — a length-`(E - 1)` array with one LSF per pixel. Polynomial-based forms (`Linear`, `Polynomial`, `Chebyshev`, `Legendre`, `Bernstein`) override `integrate()` to use the exact antiderivative after the analytic Gaussian-moment convolution `_gaussian_convolve_poly`, dispatched through `_convolved_polyint` (scalar LSF → `_polyint_at`; per-pixel LSF → `_polyint_convolved_per_interval`, a running sum of exact per-pixel integrals). Non-polynomial forms inherit the base-class default: a midpoint-rule cumulative sum via `self.evaluate`. `Template` loads a user-supplied file (any format readable by `astropy.table.Table.read`) with a wavelength column (identified by a length unit) and one or more flux columns; each flux column becomes a `{col}_scale` parameter. It evaluates templates in the rest frame via `jnp.interp` and normalises so that `{col}_scale` equals the flux at `norm_wav`. `wl_unit` is the static astropy unit of the wavelengths, bounds and `norm_wav` passed in (canonical unit in the model, `spectrum.unit` in `compute_scales`); forms that work internally in a fixed unit (`Blackbody`, `ModifiedBlackbody`, `AttenuatedBlackbody`, `DLAPowerLaw`) convert with `ContinuumForm._unit_factor(to, wl_unit)` instead of a factor cached from the region's authoring unit, so a config written in one unit works with spectra in another (these forms raise `ValueError` if `wl_unit` is omitted; they never guess from the region's unit). Private helpers `_cheb_to_mono_matrix` and `_bernstein_to_mono_matrix` provide static basis-conversion matrices cached at form construction time.

**`unite/continuum/compute.py`** — Continuum evaluation functions shared by `model.py` and `evaluate.py`: `eval_continuum` (total continuum at arbitrary wavelength points), `eval_continuum_regions` (per-region contributions for decomposition), `integrate_continuum_regions` / `integrate_continuum` (delegate to each form's `integrate()` method on the spectrum-level edge topology; this is the single analytic-mode continuum computation shared by the likelihood and `evaluate_model`, so predictions are exactly the fitted model). `integrate_continuum_regions` takes `(edges, args, context, z_sys, lsf_fwhm_per_region, region_mask, lsf_fwhm_per_interval)` and returns one length-`(E - 1)` per-pixel-averaged array per region; `integrate_continuum` sums/groups them. The caller applies the spectrum's `keep_mask` to drop entries that span inter-pixel gaps. `region_lsf_fwhm` and `interval_lsf_fwhm` build the per-region and per-pixel LSF inputs.

**`unite/continuum/functions.py`** — JAX-compatible continuum evaluation kernels used by `ContinuumForm.evaluate()`.

**`unite/continuum/fit.py`** — `fit_continuum_form`, `ContinuumFitResult` for non-Bayesian continuum fitting (used by `compute_scales`).

#### Spectrum Handling

**`unite/spectrum/`** — Spectrum and collection module (separate from instrument):

- `spectrum.py` — `Spectrum` single-spectrum container: pixel edges (`low`, `high`), flux/error as `astropy.units.Quantity`, `Disperser`, optional scalar or per-pixel `error_scale`. Computes and exposes the unique-edge topology used by analytic mode: `edges` (length `E = npix + num_gaps + 1`, unique sorted), `keep_mask` (length `E - 1`, False where the corresponding `diff(edges)` entry spans an inter-pixel gap), `midpoints`, `widths`, `pixel_idx`. The topology lets each line/continuum CDF be evaluated once per unique edge — adjacent pixels share an edge, so total CDF evaluations are ~half what a per-pixel `(low, high)` pair would require.
- `collection.py` — `Spectra` collection with `redshift`, `canonical_unit`, `line_scale`/`continuum_scale` (Quantities). `compute_scales()` masks lines, fits polynomial continuum, measures peak for line scale; `error_scale=True` computes per-region error scaling. `prepare()` filters configs for coverage (with `keep_overlap_images=True`, default, an item whose order-*m* overlap image lands on a spectrum is kept even without first-order coverage, with a warning for lines); sets `prepared_line_config`/`prepared_cont_config` on the object.
- `loaders.py` — `from_arrays()`, `from_DJA()` (JWST/NIRSpec DJA FITS), `from_sdss_fits()` loader functions.

#### Instrument Handling

**`unite/instrument/base.py`** — `Disperser` ABC with abstract `R(wavelength)` and `dlam_dpix(wavelength)`. Calibration tokens (subclasses of `CalibParam`, each with a `site_prefix`): `RScale` (resolving power scale), `FluxScale` (flux normalization), `PixOffset` (pixel shift), `OrderScale` (scale on a higher-order throughput ratio). Sharing = same token instance on multiple dispersers → single model parameter. `Disperser.calibration_tokens()` yields every `(slot, token)` pair — the fixed `CALIB_SLOTS` (`r_scale`, `flux_scale`, `pix_offset`) then `order_scale_{m}` per overlap order — and is the single enumeration used by naming, repr, serialization and `ModelBuilder` registration. `Disperser(order_overlap=[OrderOverlap, ...])` (forwarded by every subclass; validated, sorted by order, no duplicates); `supports_order_overlap = False` on `PRISM`, `NIRSpec('prism')`, `DESIDisperser`, `SDSSDisperser` makes it warn (not raise).

**`unite/instrument/overlap.py`** — `OrderOverlap(order, path, *, column=None, scale=None)`: file-based order-*m* throughput ratio `r_m` (f_lambda convention, indexed by **observed** wavelength, relative to nominal first-order throughput). Reads any `Table.read` format: one length-unit wavelength column (strictly increasing) and a dimensionless ratio column (`throughput_ratio`, or the only other column, or `column=`); flux-unit columns are rejected. `evaluate(wavelength, unit)` is `jnp.interp`, zero outside the table; `support` / `support_bounds(unit)`. `__eq__` on `(order, path, column)`. Exported from `unite.instrument` with `OrderScale`.

**`unite/instrument/generic.py`** — `GenericDisperser` (user-supplied JAX callables for R and dλ/dpix), `SimpleDisperser` (pixel-grid wavelength array). **Only importable via `unite.instrument.generic`** — not re-exported from `unite.instrument`.

**`unite/instrument/config.py`** — `InstrumentConfig`: collects dispersers, serializes calibration tokens (hoisted to top-level `calib_params` in YAML; `OrderScale` registered as `'OrderScale'`). Disperser entries with overlap gain an `order_overlap` list of `{order, path, scale[, column]}` (key omitted otherwise; `column` only when not `throughput_ratio`); a missing ratio file raises `FileNotFoundError` on load. Disperser registry for round-trip deserialization. Anonymous unshared tokens are named `{prefix}_{disperser}{slot qualifier}` (e.g. `order_scale_G140M_2`), shared ones `{prefix}_a`, ….

**`unite/instrument/nirspec/`** — `G140H`, `G140M`, `G235H`, `G235M`, `G395H`, `G395M`, `PRISM` dispersers.

**`unite/instrument/sdss/`** — `SDSSDisperser`.

### Design Principles

- **Matrices encode sharing, priors encode relationships.** Matrices map shared tokens to lines. Dependent priors (topologically sorted at model-build time) handle inter-parameter constraints (e.g., broad fwhm > narrow fwhm + 150 km/s). This enables arbitrary-depth dependency chains.
- **Profiles declare their needs.** Each `Profile` subclass declares required fwhm parameters via `fwhm_names()`. The matrix and model systems handle them generically.
- **User controls the sampler.** `ModelBuilder.build()` returns `(model_fn, model_args)` for use with any numpyro sampler. `ModelBuilder.fit()` provides a NUTS convenience wrapper for common use cases.
- **Serialization is first-class.** Every config object has `to_dict()` / `from_dict()`. YAML is the interchange format. Round-trip correctness is tested.

## Key Conventions

- **JAX-first**: All internal arrays use `jax.numpy` (jnp); all math must be JAX-jittable. JAX 64-bit is enabled via `JAX_ENABLE_X64=1`.
- **Units at boundaries**: Astropy units for input validation; internal JAX arrays are unitless. NIRSpec dispersers expect wavelengths in microns. `Spectrum` flux/error must be `astropy.units.Quantity` with f_lambda units.
- **Imports**: `Spectrum`, `Spectra`, and loaders (`from_arrays`, `from_DJA`, `from_sdss_fits`) import from `unite.spectrum`. `GenericDisperser`, `SimpleDisperser` import from `unite.instrument.generic`. `unite.instrument` exports only `RScale`, `FluxScale`, `PixOffset`, `OrderScale`, `OrderOverlap`, `InstrumentConfig`.
- **Docstrings**: NumPy-style (numpydoc convention) required for all public classes and methods.
- **Type hints**: Use `jax.typing.ArrayLike` for flexible array inputs; `astropy.units.Quantity` for physical quantities.
- **Code style**: Ruff with single quotes, 88-char line length. `N802` is ignored (uppercase `R` function allowed per physics convention).
- **Parameter site names**: The `name` argument on tokens is a human-readable label. The numpyro site name is the label with a type-specific prefix prepended at model-build time (e.g. `z_` for redshifts, `flux_` for fluxes, `tau_` for optical depths).
- **Flux vs tau parametrization**: Lines parametrized by `Flux` are additive profiles scaled by integrated flux (can be positive or negative — negative flux is useful for placing non-detection constraints). Lines parametrized by `Tau` (dimensionless optical depth) produce multiplicative transmission `T = exp(-tau * phi)` applied to emission/continuum. Any profile shape can be used with either parametrization — the distinction is made by passing `tau=Tau()` to `add_line` (defaults to `Flux()` if neither is specified; passing both raises `TypeError`). Tau is never mixed with `flux_scale` — they flow through separate matrices (`flux_matrix` vs `tau_matrix`). A covering fraction is folded into an effective per-absorber optical depth `-log(1 - cf*(1 - exp(-tau*phi)))` (`_compose._effective_depth`), so absorbers still compose by summing depths (independent screens).
- **Tests**: `pytest` with `xfail_strict=True` and warnings treated as errors. Coverage tracks branches.
- **Formatting, Linting, and Type Checking**: We use ruff for formatting and linting as well as ty (Astral) for type checking. These are all part of our CI tests with Pixi tasks.
- **`absorption.py`**: Top-level standalone module (not yet part of the package) implementing JAX-jittable Balmer absorption (`balmer_transmission`, `full_balmer_transmission`) via Voigt profiles using the Humlicek W4 Faddeeva approximation. Used for post-fit HI absorption diagnostics.

## Documentation

Docs are written in MyST Markdown (`.md`) and built with Sphinx. Tutorials are executable Python scripts (`tutorial_*.py`) in `docs/tutorials/` and are auto-executed by **sphinx-gallery** to produce an `auto_tutorials/` gallery — `abort_on_example_error = True` means a broken tutorial fails the build. Ruff format/lint checks also run against `docs/tutorials/`.

Structure:

- `docs/usage/` — narrative guides (line configuration, continuum, instrument, priors, serialization, model building, inference, results)
- `docs/tutorials/` — executable example scripts processed by sphinx-gallery
- `docs/api/` — API reference auto-generated from docstrings via `autodoc` + `numpydoc`

All public classes and methods require NumPy-style docstrings. Type hints appear in the description (not the signature) via `autodoc_typehints = 'description'`.

## Benchmarks

Performance suite lives in `benchmarks/` (a Python package, separate from `tests/`). Three layers:

- `bench_kernels.py` — microbenchmarks for inner JAX primitives. Includes parametrized per-`Profile` `integrate`/`evaluate` benchmarks (auto-covers every registered `Profile` subclass via `PROFILE_CLASSES` in `_helpers.py`).
- `bench_endtoend.py` — `log_density` and `value_and_grad` of the full numpyro model on three canonical configs (`minimal`, `single_grating`, `multi_grating`), plus parametrized variants over both `integration_mode` values and an absorber-only A/B against pure-emission single-grating. Short MCMC runs are included as `@pytest.mark.slow`.
- `bench_compile.py` — cold-cache JIT trace + lowering time, measured via `benchmark.pedantic` + `jax.clear_caches()` between rounds. All `@pytest.mark.slow`.
- `bench_overlap.py` — higher-order grating overlap: `log_density`, value+grad and `evaluate_model` on the `overlap_by_mode` fixture (`[analytic|convolution]-[off|on]`; each on/off pair differs only by the second-order term, so their ratio is its cost), plus a slow cold-cache compile benchmark.

Shared scaffolding:

- `benchmarks/_helpers.py` — `Bench` container, `block()`, synthetic-spectrum factory, three canonical `cfg_*` builders (`cfg_minimal`, `cfg_single_grating`, `cfg_single_grating_with_absorber`, `cfg_multi_grating`), `cfg_overlap` with `write_overlap_ratio`/`make_overlap_spectrum` (3000–8000 Å, 2000 pixels, optional second-order overlap), `PROFILE_CLASSES`, `default_param_for(name)`.
- `benchmarks/conftest.py` — session-scoped fixtures (`minimal_bench`, `single_grating_bench`, `single_grating_absorber_bench`, `multi_grating_bench`), a parametrized `single_grating_by_mode` fixture covering all three integration modes, and `overlap_by_mode` (integration mode × overlap off/on).
- `profiling/profile_fit.py` — standalone CLI: runs a fit under `jax.profiler.trace` (Perfetto trace), with `--memory` for a device-memory pprof and `--pyinstrument` for a Python sampling profile.

### Running

```bash
pixi run bench              # full local wall-time suite (pytest-benchmark)
pixi run bench-save         # save baseline JSON under .benchmarks/
pixi run bench-compare      # compare current vs baseline
pixi run profile            # write a Perfetto trace to traces/
pixi run profile-mem        # also dump device memory pprof
```

Benchmarks are **local only** (no CI): `bench-save` records a fast-set run under `.benchmarks/<machine>/` (gitignored; the file name carries the commit hash and `_uncommitted-changes` if the tree was dirty), and `bench-compare` runs the fast set against the latest saved run (or `--benchmark-compare=NNNN` for an older one). Benchmarks are matched by name, so a branch that adds one just shows it as new. Dependency versions are pinned per commit by `pixi.lock`, so a commit hash identifies the environment.

### Adding a benchmark

- Name files `bench_*.py` and functions `test_*` so they're picked up by `python_files = ["test_*.py", "bench_*.py"]`.
- JIT-compile the target, call once to warm the cache, then `benchmark(lambda: block(fn(...)))`. Always `block_until_ready()` — otherwise you measure async dispatch, not compute.
- Mark anything taking more than ~0.5 s with `@pytest.mark.slow` (CI excludes those).
- New `Profile` subclasses auto-appear in the per-profile benchmarks if added to `PROFILE_CLASSES` in `_helpers.py`. New profile param names (beyond `fwhm_*`, `h3`/`h4`, `alpha`) need an entry in `default_param_for`.
- New integration modes need to be added to `INTEGRATION_MODES` in `conftest.py` so the parametrized fixture covers them.

## CI/CD

Four GitHub Actions workflows, all targeting `main`:

| Workflow          | Trigger                                      | Purpose                                                                             |
| ----------------- | -------------------------------------------- | ----------------------------------------------------------------------------------- |
| `ci.yml`          | push/PR to `main`                            | format check, lint, tests on Python 3.12–3.14; coverage uploaded to Codecov on 3.14 |
| `docs.yml`        | PR to `main` + manual                        | builds Sphinx docs (including executing all tutorials)                              |
| `autorelease.yml` | push to `main` when `pyproject.toml` changes | creates a GitHub Release for the new version tag                                    |
| `publish.yml`     | GitHub Release published                     | builds sdist + wheel, publishes to PyPI via trusted publishing                      |

**Release process:** bump `version` in `pyproject.toml`, merge to `main` → `autorelease.yml` creates the tag/release → `publish.yml` pushes to PyPI automatically.

## README Maintenance

The `README.md` is the primary user-facing description of `unite`'s capabilities. Keep it in sync with the code when making significant changes. The sections most likely to drift:

- **"What it does"** bullet list — update when adding/removing profile types, continuum forms, integration modes, or major features (e.g. new absorber position options, new instruments).
- **"Quick Start"** code example — update the imports and API calls when the public interface changes (e.g. new token types, renamed arguments, new result-extraction signatures).
- **Profile list** (`unite/line/library.py`) — each registered `Profile` subclass should appear in the README bullet for line profiles.
- **Continuum form list** (`unite/continuum/library.py`) — each registered `ContinuumForm` subclass should appear in the README bullet for continuum models.
- **Integration modes** (`ModelBuilder.build(integration_mode=...)`) — both modes (`'analytic'`, `'convolution'`) should be described.
- **Absorption support** — mention tau-parametrized lines and per-component `zorder` depth ordering whenever documenting the model.

Do **not** add implementation detail, internal module paths, or scientific caveats to the README; those belong in `CLAUDE.md` (Scientific Assumptions) or the Sphinx docs.

## Scientific Assumptions

- Spectral LSF is assumed to be Gaussian. Therefore all lines, even if intrinsically Lorentzian, exponential, or Voigt, are analytically convolved with a Gaussian LSF. E.g. a Voigt adds the LSF fwhm in quadrature to the intrinsic Gaussian fwhm, but not the Lorentzian fwhm. So a Lorentzian line is actually a pseudo-Voigt with `fwhm_gauss` = LSF fwhm and `fwhm_lorentz` = intrinsic Lorentzian fwhm.
- Two integration modes are available, selectable via `integration_mode` on `ModelBuilder.build()`:
  - **Analytic** (default): All line profiles are evaluated as a cumulative array on the unique-edge topology of each `Spectrum`; `jnp.diff` then masking via `keep_mask` recovers per-pixel integrals. For profiles with analytic CDFs (`Gaussian`, `Voigt`, `SEMG`, …) this is the exact CDF at each edge; `SkewVoigt` falls back to a cumulative midpoint-rule sum via its `evaluate` kernel (numerically identical to the prior midpoint behaviour). The LSF FWHM is evaluated **per edge** and combined per-edge with the intrinsic Gaussian widths inside each kernel — this is a per-edge variable-LSF approximation that is strictly better than a single per-line scalar (exact in both the resolved-line and asymptotic limits, conserving total flux). Polynomial-based continuum forms (`Linear`, `Polynomial`, `Chebyshev`, `Legendre`, `Bernstein`) likewise use the exact antiderivative at edges rather than midpoint evaluation; each pixel is integrated with the polynomial convolved by the LSF **of that pixel** (mean of its two edge LSFs), which reproduces convolution mode's output-position `p ⊗ G_σ(x)` to ~1e-6 and, unlike a per-edge cumulative scheme, adds no spurious `σσ'p'` term. However, for tau-parametrized lines the model computes `exp(-tau * ∫phi)` rather than `∫F * exp(-tau * phi)` — i.e. each profile is integrated before the nonlinear transmission is applied to the flux. This is accurate when the profile varies slowly across a pixel, but introduces an approximation for tau lines that are unresolved or marginally resolved.
  - **Convolution**: The intrinsic model (LSF=0) is evaluated on a uniform fine sub-pixel grid of `n_super` points per pixel (default 10), pixel-averaged, then numerically convolved with the wavelength-dependent Gaussian LSF via a banded spatially-varying kernel (`unite/_lsf.py`). This correctly computes `LSF ⊗ [F · exp(-tau · phi_intrinsic)]`, eliminating both the pixel-integration approximation and the LSF pre-convolution approximation, and applying LSF to all continuum forms (including non-polynomial). The kernel half-width `conv_half_width` is auto-computed at build time as `ceil(4 sigma_max / dlam_min)` pixels. At the spectral boundaries the wavelength grid is linearly extrapolated with the local pixel spacing so the Gaussian kernel falls off correctly; model values are constant-extrapolated (edge-extended) rather than zero-padded, reflecting the assumption that the continuum does not abruptly drop to zero at the fit-region edge.
- **Higher-order grating overlap**: with `order_overlap` on a disperser the model is `FluxScale * [F(λ) + Σ_m OrderScale_m r_m(λ) F(λ/m)]`, where `F` is the full source model (lines, absorbers via the same composition and `zorder`, continuum). `F(λ/m)` is evaluated on the **offset-corrected** pixel grid divided by *m* (`PixOffset` is the same pixel displacement in every order) and `r_m` at the offset-corrected pixel midpoints; the pixel average is a flux density, so there is no Jacobian. The order-*m* image has `R_m(λ/m) = m R(λ/m)` at the photon wavelength (`RScale` applies to `R`): analytic mode integrates lines/continuum over the photon edges with LSF `λ/(m R(λ))`; convolution mode convolves `r_m(x) F(x/m)` on the observed axis with FWHM `(x/m)/R(x/m)` over the window widened by the kernel reach (auto `conv_half_width` covers these kernels). Continuum-region masks for the overlap are static per order (unshifted `edges / m`). No change to coverage filtering: lines/regions at `λ/m` contribute only if first-order coverage keeps them; `build()` warns on no active pixels and on source windows with first-order data but no/partial continuum coverage (data judged from the untrimmed spectra). `SpectrumPrediction.overlap[m]` (includes `FluxScale` and `OrderScale`) satisfies `sum(lines) + sum(continuum_regions) + sum(overlap.values()) == total`; `lines`/absorber entries stay first-order only; `evaluate_intrinsic` excludes the overlap. Ground-based telluric/extinction factors `T(λ/m)/T(λ)` must be folded into the ratio file.
- **LSF pre-convolution of tau profiles (analytic mode)**: In analytic mode the absorption profile `phi(λ)` used in `exp(-tau * phi)` is the LSF-convolved profile, not the intrinsic one. The physically correct observable is `LSF ⊗ [F · exp(-tau · phi_intrinsic)]`, but computing this would require convolving the nonlinear product over the full multi-pixel LSF kernel — this is what convolution mode does. The approximation is accurate when (a) the absorber is well-resolved (intrinsic FWHM ≫ LSF FWHM) — phi_LSF ≈ phi_intrinsic — or (b) the line is optically thin (tau ≪ 1) — the integrand is linear in phi and convolution distributes. For **unresolved, optically thick absorbers** (e.g. narrow ISM lines at moderate spectral resolution) the approximation breaks down: the LSF-broadened profile has a lower peak than the intrinsic profile, so the code underestimates the absorption depth for a given tau, biasing inferred tau values high and misrepresenting the curve of growth. Use convolution mode in that regime.
- **Continuum LSF convolution**: Polynomial-based continuum forms (`Linear`, `Polynomial`, `Chebyshev`, `Legendre`, `Bernstein`) are analytically convolved with the Gaussian LSF by transforming monomial coefficients using the Gaussian moment formula, using one LSF per pixel in analytic mode (forms declare this with `ContinuumForm.supports_interval_lsf`; others get one scalar per region). Non-polynomial forms (`PowerLaw`, `BSpline`, `Blackbody`, `ModifiedBlackbody`, `AttenuatedBlackbody`) ignore the LSF — their curvature is assumed slowly varying at spectral resolution. For Chebyshev/Bernstein, the LSF FWHM is rescaled into the normalised coordinate domain before convolution. The default `ContinuumForm.integrate()` evaluates at pixel centres; subclasses may override for exact pixel integration.
- **Rest-frame continuum forms**: forms with a physical interpretation are parametrized in the rest frame so fitted values do not depend on the source redshift. `Blackbody`, `ModifiedBlackbody` and `AttenuatedBlackbody` evaluate the Planck function (and, for `AttenuatedBlackbody`, the extinction curve) at `λ_obs / (1 + z_sys)`, where `z_sys` is the fixed `Spectra.redshift`: `temperature` is the rest-frame temperature and `tau_v` the optical depth at rest-frame `lambda_ext`. `DLAPowerLaw` and `Template` were already rest-frame. `scale` is always the *observed* flux density at `norm_wav`. `PowerLaw` is frame-invariant (only wavelength ratios enter), and the polynomial/spline forms are phenomenological and stay in observed-frame coordinates. Because `z_sys` is fixed, an error in the supplied redshift maps directly onto `temperature` (`DLAPowerLaw` carries its own `redshift` offset parameter for this).
- **Template LSF handling**: `Template` is not convolved with the LSF in **analytic mode** — `Template.evaluate()` ignores the `lsf_fwhm` argument and returns raw interpolated values; the base-class midpoint-rule `integrate()` calls `evaluate()` without convolution. In **convolution mode** the template pointwise values are passed through the full numerical LSF kernel along with all other model components. However, the kernel assumes the template is intrinsically unresolved (delta-function resolution); if the template already has native spectral resolution (e.g. a stellar population model convolved to some library resolution), the instrument LSF is applied on top of that, potentially over-convolving the model. Users should either deconvolve templates to a native resolution below the instrument LSF before use, or accept that the effective resolution of the template component in convolution mode is the convolution of the template's native resolution with the instrument LSF.
