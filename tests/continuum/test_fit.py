"""Tests for unite.continuum.fit (fit_continuum_form and helpers)."""

import astropy.units as u
import jax.numpy as jnp
import numpy as np
import pytest

from unite.continuum.fit import ContinuumFitResult, _initial_guess, fit_continuum_form
from unite.continuum.library import (
    Blackbody,
    Chebyshev,
    DLAPowerLaw,
    Linear,
    ModifiedBlackbody,
    Polynomial,
    PowerLaw,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

CENTER = 1.0  # microns
N = 30
WL = jnp.linspace(0.8, 1.2, N)
OBS_LOW = 0.8
OBS_HIGH = 1.2
ERROR = jnp.ones(N) * 0.01


# ---------------------------------------------------------------------------
# Linear forms
# ---------------------------------------------------------------------------


class TestFitLinear:
    """fit_continuum_form with is_linear=True forms."""

    def test_linear_recovers_params(self):
        """Fit a known linear continuum and check params are close."""
        # True: scale=2.0, angle=1.0, center=1.0
        form = Linear()
        true_params = {'scale': 2.0, 'angle': 1.0, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH)

        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)

        assert isinstance(result, ContinuumFitResult)
        assert result.params['scale'] == pytest.approx(2.0, abs=1e-4)
        assert result.params['angle'] == pytest.approx(1.0, abs=1e-4)
        assert result.params['norm_wav'] == pytest.approx(CENTER)

    def test_linear_norm_wav_default(self):
        """norm_wav defaults to center when not provided."""
        form = Linear()
        flux = jnp.ones(N)
        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)
        assert result.params['norm_wav'] == pytest.approx(CENTER)

    def test_linear_explicit_norm_wav(self):
        """Passing norm_wav explicitly uses that value."""
        form = Linear()
        flux = jnp.ones(N)
        result = fit_continuum_form(
            form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH, norm_wav=0.9
        )
        assert result.params['norm_wav'] == pytest.approx(0.9)

    def test_linear_chi2_red_computed(self):
        """chi2_red is a float when dof > 0."""
        form = Linear()
        flux = jnp.ones(N)
        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)
        assert result.chi2_red is not None
        assert isinstance(result.chi2_red, float)
        assert result.dof > 0

    def test_polynomial_fit(self):
        """Polynomial (degree=2) is linear and recovers params."""
        form = Polynomial(degree=2)
        true_params = {'scale': 2.0, 'c1': 0.5, 'c2': -0.2, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH)

        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)

        assert result.params['scale'] == pytest.approx(2.0, abs=1e-3)
        assert result.params['c1'] == pytest.approx(0.5, abs=1e-3)

    def test_chebyshev_fit(self):
        """Chebyshev (order=2) is linear."""
        form = Chebyshev(order=2, stretch=1)
        true_params = {'scale': 1.0, 'c1': 0.3, 'c2': 0.05, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH)

        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)
        assert isinstance(result, ContinuumFitResult)
        assert result.params['scale'] == pytest.approx(1.0, abs=1e-3)

    def test_chi2_red_none_when_dof_zero(self):
        """chi2_red is None when n_data == n_params (dof=0)."""
        # Linear has 2 params; use 2 data points
        form = Linear()
        wl = jnp.array([0.9, 1.1])
        flux = jnp.array([1.0, 2.0])
        err = jnp.array([0.01, 0.01])
        result = fit_continuum_form(form, wl, flux, err, CENTER, OBS_LOW, OBS_HIGH)
        assert result.chi2_red is None
        assert result.dof == 0

    def test_model_shape_matches_input(self):
        """model in result has same shape as input wavelength."""
        form = Linear()
        flux = jnp.ones(N)
        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)
        assert result.model.shape == (N,)


# ---------------------------------------------------------------------------
# Nonlinear forms
# ---------------------------------------------------------------------------


class TestFitNonlinear:
    """fit_continuum_form with is_linear=False forms (Gauss-Newton)."""

    def test_blackbody_fit_converges(self):
        """Blackbody fit converges to reasonable parameters."""
        form = Blackbody()
        true_params = {'scale': 1e-3, 'temperature': 5000.0, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH, wl_unit=u.um)

        result = fit_continuum_form(
            form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH, wl_unit=u.um
        )

        assert isinstance(result, ContinuumFitResult)
        assert result.params['temperature'] == pytest.approx(5000.0, rel=0.05)
        assert result.params['scale'] == pytest.approx(1e-3, rel=0.1)

    def test_powerlaw_fit(self):
        """PowerLaw is nonlinear (Gauss-Newton) and recovers params."""
        form = PowerLaw()
        true_params = {'scale': 1.5, 'beta': -1.0, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH)

        result = fit_continuum_form(form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH)

        assert result.params['scale'] == pytest.approx(1.5, rel=0.05)
        assert result.params['beta'] == pytest.approx(-1.0, abs=0.1)

    def test_badly_scaled_parameters_all_fitted(self):
        """Parameters of very different magnitude are all moved by the solver.

        ``scale ~ 1e-19`` next to an O(1) ``beta`` makes the Jacobian columns
        differ by many orders of magnitude; an unequilibrated ``lstsq`` drops the
        small ones and leaves ``beta`` at its initial value.
        """
        form = PowerLaw()
        true_params = {'scale': 1e-19, 'beta': -2.0, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH)

        result = fit_continuum_form(
            form, WL, flux, ERROR * 1e-19, CENTER, OBS_LOW, OBS_HIGH
        )

        assert result.params['scale'] == pytest.approx(1e-19, rel=0.02)
        assert result.params['beta'] == pytest.approx(-2.0, abs=0.05)

    @pytest.mark.parametrize('z_sys', [0.0, 1.0, 3.0])
    def test_blackbody_temperature_is_rest_frame(self, z_sys):
        """A source with rest-frame T = 8000 K is fitted with T = 8000 K at any z.

        The data come from the Planck function on rest-frame wavelengths, not from
        the form under test, so this fails if the form uses observed wavelengths.
        """
        from unite.continuum.functions import planck_function

        form = Blackbody()
        wl = jnp.linspace(1.2, 2.4, 40) * (1.0 + z_sys) / 2.0  # fixed rest coverage
        lo, hi = float(wl[0]), float(wl[-1])
        center = 0.5 * (lo + hi)
        flux = 1e-3 * planck_function(
            wl / (1.0 + z_sys), 8000.0, center / (1.0 + z_sys)
        )

        result = fit_continuum_form(
            form,
            wl,
            flux,
            jnp.full(wl.shape, 1e-6),
            center,
            lo,
            hi,
            z_sys=z_sys,
            wl_unit=u.um,
        )
        assert result.params['temperature'] == pytest.approx(8000.0, rel=0.02)
        assert result.params['scale'] == pytest.approx(1e-3, rel=0.02)

    def test_modified_blackbody_fit_converges(self):
        """ModifiedBlackbody fit runs and returns valid params."""
        form = ModifiedBlackbody()
        true_params = {
            'scale': 1e-3,
            'temperature': 5000.0,
            'beta': 2.0,
            'norm_wav': CENTER,
        }
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH, wl_unit=u.um)

        result = fit_continuum_form(
            form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH, wl_unit=u.um
        )

        assert isinstance(result, ContinuumFitResult)
        assert 'temperature' in result.params
        assert 'scale' in result.params
        assert 'beta' in result.params

    def test_nonlinear_chi2_red_computed(self):
        """chi2_red is a float (not None) for well-constrained nonlinear fit."""
        form = Blackbody()
        true_params = {'scale': 1e-3, 'temperature': 5000.0, 'norm_wav': CENTER}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH, wl_unit=u.um)

        result = fit_continuum_form(
            form, WL, flux, ERROR, CENTER, OBS_LOW, OBS_HIGH, wl_unit=u.um
        )
        assert result.chi2_red is not None

    def test_nonlinear_explicit_norm_wav(self):
        """Explicit norm_wav is used in nonlinear fit."""
        form = Blackbody()
        true_params = {'scale': 1e-3, 'temperature': 5000.0, 'norm_wav': 0.9}
        flux = form.evaluate(WL, CENTER, true_params, OBS_LOW, OBS_HIGH, wl_unit=u.um)

        result = fit_continuum_form(
            form,
            WL,
            flux,
            ERROR * 1e-3,
            CENTER,
            OBS_LOW,
            OBS_HIGH,
            norm_wav=0.9,
            wl_unit=u.um,
        )
        assert result.params['norm_wav'] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# DLAPowerLaw (GH issue 30)
# ---------------------------------------------------------------------------

Z_DLA = 5.36
# microns.  The DLA window brackets Lya at Z_DLA; the no-DLA window lies redward
# of it (rest 1415-1730 A, like the CIV windows in the issue).
DLA_WL = jnp.linspace(0.74, 0.88, 300)
NO_DLA_WL = jnp.linspace(0.90, 1.10, 300)
DLA_ERROR = jnp.full(300, 1e-21)


def _dla_form(wl):
    form = DLAPowerLaw()
    form._prepare(wl[0] * u.um, wl[-1] * u.um)
    return form


@pytest.mark.parametrize('with_dla', [True, False], ids=['dla', 'no_dla'])
def test_dla_fit_recovers_params(with_dla):
    """DLAPowerLaw fit returns finite, correctly recovered params (GH issue 30).

    Parameters other than ``scale``/``temperature`` used to start at 0.0, so
    ``b = 0`` produced a ZeroDivisionError or an all-NaN fit.  Separately, badly
    scaled Jacobian columns left everything except ``scale`` frozen, so the
    assertions below check recovery and not just finiteness.

    The no-DLA window is redward of Lya, where the unconstrained DLA parameters
    can trade off against ``beta``, so only quantities the data determine are
    asserted there: the fit must reach at least as good a chi^2 as the model
    that generated the data (which fails if the optimizer stops before
    converging) and reproduce the true continuum.
    """
    wl = DLA_WL if with_dla else NO_DLA_WL
    center = float(wl.mean())
    form = _dla_form(wl)
    true = {
        'scale': 1e-19,
        'beta': -0.8,  # differs from the initial guess so it must be fitted
        'norm_wav': center,
        'log_NHI': 20.5,
        'b': 50.0,
        'redshift': 0.0,
    }
    if with_dla:
        truth = form.evaluate(
            wl, center, true, wl[0], wl[-1], z_sys=Z_DLA, wl_unit=u.um
        )
    else:
        truth = 1e-19 * (wl / center) ** -0.8
    flux = truth + np.random.default_rng(0).normal(0, 1e-21, truth.shape)

    result = fit_continuum_form(
        form,
        wl,
        flux,
        DLA_ERROR,
        center,
        float(wl[0]),
        float(wl[-1]),
        z_sys=Z_DLA,
        wl_unit=u.um,
    )
    assert all(np.isfinite(v) for v in result.params.values()), result.params
    assert result.chi2_red is None or np.isfinite(result.chi2_red)
    assert bool(jnp.all(jnp.isfinite(result.model)))

    # The generating model lies in the fitted family, so a converged fit can do no
    # worse than it.  (Stopping at the iteration cap did, in the lowest-deps CI.)
    chi2_truth = float(jnp.sum(((flux - truth) / DLA_ERROR) ** 2)) / result.dof
    assert result.chi2_red <= chi2_truth + 1e-3

    assert result.params['scale'] == pytest.approx(1e-19, rel=0.02)
    if with_dla:
        assert result.params['beta'] == pytest.approx(-0.8, abs=0.05)
        # b is only weakly constrained by damping wings, so it is not asserted.
        assert result.params['log_NHI'] == pytest.approx(20.5, abs=0.1)
    else:
        # beta is degenerate with the DLA wing here; check the curve instead.
        assert float(jnp.max(jnp.abs(result.model / truth - 1.0))) < 0.02


# ---------------------------------------------------------------------------
# _initial_guess helper
# ---------------------------------------------------------------------------


class TestInitialGuess:
    """_initial_guess covers all name branches."""

    def test_scale_branch(self):
        """'scale' param gets median of flux."""
        flux = jnp.array([2.0, 4.0, 6.0])
        x0 = _initial_guess(['scale'], flux)
        assert float(x0[0]) == pytest.approx(4.0, abs=0.1)

    def test_temperature_branch(self):
        """'temperature' param gets 5000.0."""
        flux = jnp.ones(5)
        x0 = _initial_guess(['temperature'], flux)
        assert float(x0[0]) == pytest.approx(5000.0)

    def test_other_branch(self):
        """Unknown param names get 0.0."""
        flux = jnp.ones(5)
        x0 = _initial_guess(['beta'], flux)
        assert float(x0[0]) == pytest.approx(0.0)

    def test_multiple_params(self):
        """Multiple params are stacked in order."""
        flux = jnp.array([3.0, 3.0, 3.0])
        x0 = _initial_guess(['scale', 'temperature', 'beta'], flux)
        assert x0.shape == (3,)
        assert float(x0[0]) == pytest.approx(3.0, abs=0.1)
        assert float(x0[1]) == pytest.approx(5000.0)
        assert float(x0[2]) == pytest.approx(0.0)
