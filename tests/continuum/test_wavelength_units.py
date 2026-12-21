"""Continuum forms must not depend on the unit the region was authored in.

Regression tests for the wavelength-unit mismatch behind GH issue 30: forms that
convert wavelengths internally (the blackbodies and ``DLAPowerLaw``) used to
cache a conversion factor from the *region's* unit, but were evaluated with
wavelengths in the spectrum's / canonical unit.  A config written in Angstrom
and a spectrum in microns then gave NaN (blackbodies) or an all-zero
continuum (DLA).
"""

import astropy.units as u
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from unite import line, prior
from unite.continuum import (
    AttenuatedBlackbody,
    Blackbody,
    ContinuumConfiguration,
    DLAPowerLaw,
    ModifiedBlackbody,
)
from unite.instrument.generic import SimpleDisperser
from unite.model import ModelBuilder
from unite.spectrum import Spectra, Spectrum

Z = 5.359
UNIT_FORMS = [Blackbody, ModifiedBlackbody, AttenuatedBlackbody, DLAPowerLaw]
FORM_IDS = [f.__name__ for f in UNIT_FORMS]

# Physical parameters (norm_wav handled per unit below).
_PARAMS = {
    'scale': 1.0,
    'temperature': 5000.0,
    'beta': -1.0,
    'alpha': -1.0,
    'tau_v': 0.5,
    'log_NHI': 20.0,
    'b': 50.0,
    'redshift': 0.0,
}


def _params(form, norm_wav):
    p = {k: v for k, v in _PARAMS.items() if k in form.param_names()}
    p['norm_wav'] = norm_wav
    return p


# Observed wavelengths for a z=Z source, 1400-1700 A rest (redward of Lya).
_WL_UM = np.linspace(0.90, 1.10, 25)
_WL_AA = _WL_UM * 1e4


@pytest.mark.parametrize('prepared_unit', [u.AA, u.um], ids=['prep_AA', 'prep_um'])
@pytest.mark.parametrize('form_cls', UNIT_FORMS, ids=FORM_IDS)
def test_evaluate_independent_of_prepared_and_evaluation_unit(form_cls, prepared_unit):
    """Same physical wavelengths in um or AA give the same flux, whatever the form
    was prepared for."""
    form = form_cls()
    low, high = (0.90 * u.um).to(prepared_unit), (1.10 * u.um).to(prepared_unit)
    form._prepare(low, high)

    out = {}
    for unit, wl in ((u.um, _WL_UM), (u.AA, _WL_AA)):
        nw = float((1.0 * u.um).to(unit).value)
        lo, hi = float(wl[0]), float(wl[-1])
        out[unit] = np.asarray(
            form.evaluate(
                jnp.asarray(wl),
                0.5 * (lo + hi),
                _params(form, nw),
                lo,
                hi,
                z_sys=Z,
                wl_unit=unit,
            )
        )
    assert np.all(np.isfinite(out[u.um]))
    assert np.any(out[u.um] != 0.0)
    np.testing.assert_allclose(out[u.um], out[u.AA], rtol=1e-10)


@pytest.mark.parametrize('form_cls', UNIT_FORMS, ids=FORM_IDS)
def test_integrate_independent_of_evaluation_unit(form_cls):
    """The default midpoint ``integrate`` forwards ``wl_unit`` to ``evaluate``."""
    form = form_cls()
    form._prepare(0.90 * u.um, 1.10 * u.um)
    cum = {}
    for unit, edges in ((u.um, _WL_UM), (u.AA, _WL_AA)):
        nw = float((1.0 * u.um).to(unit).value)
        lo, hi = float(edges[0]), float(edges[-1])
        c = form.integrate(
            jnp.asarray(edges),
            0.5 * (lo + hi),
            _params(form, nw),
            lo,
            hi,
            z_sys=Z,
            wl_unit=unit,
        )
        # Convert the integral (flux * wavelength) to a per-pixel average so the
        # two unit systems are directly comparable.
        cum[unit] = np.diff(np.asarray(c)) / np.diff(edges)
    assert np.all(np.isfinite(cum[u.um]))
    np.testing.assert_allclose(cum[u.um], cum[u.AA], rtol=1e-10)


# ---------------------------------------------------------------------------
# End to end: Angstrom config, micron spectrum (the issue's setup)
# ---------------------------------------------------------------------------

_CEN_AA = [1548.187, 1550.772]


def _spectrum(unit):
    """CIV doublet at Z on a power-law continuum, in wavelength ``unit``."""
    wl_um = np.linspace(0.85, 1.15, 900)
    wl = (wl_um * u.um).to(unit)
    flux_unit = u.Unit('1e-19 erg / (s cm2 AA)')
    rng = np.random.default_rng(1)
    sig = 0.0008
    lines = sum(
        a * np.exp(-0.5 * ((wl_um - c * (1 + Z) / 1e4) / sig) ** 2)
        for c, a in zip(_CEN_AA, (8.0, 4.0), strict=True)
    )
    flux = (3.0 * wl_um**-1.5 + lines + rng.normal(0, 0.15, wl_um.size)) * flux_unit
    d = SimpleDisperser(wavelength=wl, R=1000.0, name='g')
    half = 0.5 * np.gradient(wl)
    return Spectrum(
        low=wl - half,
        high=wl + half,
        flux=flux,
        error=np.full(wl_um.size, 0.15) * flux_unit,
        disperser=d,
        name='g',
    )


def _configs(form):
    lc = line.LineConfiguration()
    lc.add_lines(
        name=['CIV1548', 'CIV1550'],
        centers=np.array(_CEN_AA) * u.AA,  # Angstrom, like the issue
        flux=[
            line.Flux('CIV1548', prior=prior.Uniform(0, 3)),
            line.Flux('CIV1550', prior=prior.Uniform(0, 3)),
        ],
        strength=1.0,
        fwhm_gauss=line.FWHM(name='n', prior=prior.Uniform(10.0, 1000.0)),
    )
    cc = ContinuumConfiguration.from_lines(
        lc.centers, width=15_000 * u.km / u.s, form=form
    )
    return lc, cc


@pytest.mark.parametrize('form_cls', UNIT_FORMS, ids=FORM_IDS)
def test_compute_scales_same_for_angstrom_and_micron_spectra(form_cls):
    """compute_scales gives the same answer for the same data in um and in AA."""
    scales = {}
    for unit in (u.um, u.AA):
        lc, cc = _configs(form_cls())
        spectra = Spectra([_spectrum(unit)], redshift=Z)
        fl, fc = spectra.prepare(lc, cc)
        spectra.compute_scales(
            fl,
            fc,
            line_mask_width=5_000 * u.km / u.s,
            box_width=3_000 * u.km / u.s,
            error_scale=True,
        )
        scales[unit] = (spectra.continuum_scale, spectra.line_scale)

    cont_um, line_um = scales[u.um]
    cont_aa, line_aa = scales[u.AA]
    assert np.isfinite(cont_um.value) and cont_um.value > 0
    assert np.isfinite(line_um.value) and line_um.value > 0
    np.testing.assert_allclose(cont_um.to(cont_aa.unit).value, cont_aa.value, rtol=1e-6)
    # Line scale involves a box integral whose rounding differs slightly per unit.
    np.testing.assert_allclose(line_um.to(line_aa.unit).value, line_aa.value, rtol=1e-4)


@pytest.mark.parametrize('form_cls', UNIT_FORMS, ids=FORM_IDS)
def test_model_continuum_finite_and_nonzero_for_mixed_units(form_cls):
    """The built model's continuum must be finite and nonzero (um spectrum, AA config).

    Before the fix the blackbodies were NaN and ``DLAPowerLaw`` exactly zero in
    every pixel.
    """
    from numpyro.infer import Predictive

    from unite.compute import evaluate_model

    spectra = Spectra([_spectrum(u.um)], redshift=Z)
    lc, cc = _configs(form_cls())
    fl, fc = spectra.prepare(lc, cc)
    spectra.line_scale = 1e-18 * u.erg / u.s / u.cm**2
    spectra.continuum_scale = 1e-19 * u.erg / u.s / u.cm**2 / u.AA
    fn, args = ModelBuilder(fl, fc, spectra).build()
    samples = Predictive(fn, num_samples=2)(jax.random.PRNGKey(0), args)
    pred = evaluate_model(samples, args)[0]
    for name, cont in pred.continuum_regions.items():
        cont = np.asarray(cont)
        assert np.all(np.isfinite(cont)), name
        assert np.any(cont != 0.0), name
