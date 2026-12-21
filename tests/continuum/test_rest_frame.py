"""Physically parametrized continuum forms are evaluated in the rest frame.

``temperature`` of the blackbody forms is the *rest-frame* temperature and the
``AttenuatedBlackbody`` extinction curve is evaluated at rest-frame wavelengths,
so fitted values do not depend on the source redshift.  ``scale`` stays the
observed flux density at ``norm_wav``.
"""

import astropy.units as u
import jax.numpy as jnp
import numpy as np
import pytest

from unite.continuum import AttenuatedBlackbody, Blackbody, ModifiedBlackbody, PowerLaw

Z = 2.0
WL_OBS = jnp.linspace(1.2, 2.4, 40)  # um, observed; rest 0.4-0.8 um at Z
NW_OBS = 1.8
LO, HI = float(WL_OBS[0]), float(WL_OBS[-1])
PHYS = {'scale': 2.0, 'temperature': 8000.0, 'beta': 1.3, 'alpha': -1.2, 'tau_v': 0.7}


def _params(form, nw):
    p = {k: v for k, v in PHYS.items() if k in form.param_names()}
    p['norm_wav'] = nw
    return p


def _eval(form, wl, nw, z_sys):
    return np.asarray(
        form.evaluate(
            jnp.asarray(wl),
            0.5 * (LO + HI),
            _params(form, nw),
            LO,
            HI,
            z_sys=z_sys,
            wl_unit=u.um,
        )
    )


# PowerLaw is frame-invariant by construction (only ratios of wavelengths enter);
# it is included as the control for the contract.
@pytest.mark.parametrize(
    'form_cls',
    [PowerLaw, Blackbody, ModifiedBlackbody, AttenuatedBlackbody],
    ids=lambda c: c.__name__,
)
def test_redshifted_evaluation_equals_rest_frame_evaluation(form_cls):
    """Evaluating at z is evaluating the rest-frame model on rest wavelengths."""
    form = form_cls()
    at_z = _eval(form, WL_OBS, NW_OBS, Z)
    at_rest = _eval(form, np.asarray(WL_OBS) / (1 + Z), NW_OBS / (1 + Z), 0.0)
    assert np.all(np.isfinite(at_z))
    np.testing.assert_allclose(at_z, at_rest, rtol=1e-10)


@pytest.mark.parametrize(
    'form_cls', [Blackbody, ModifiedBlackbody], ids=lambda c: c.__name__
)
def test_rest_temperature_is_observed_temperature_times_one_plus_z(form_cls):
    """A redshifted blackbody is a blackbody at T / (1 + z) in the observed frame."""
    form = form_cls()
    rest = _eval(form, WL_OBS, NW_OBS, Z)

    observed_form_params = _params(form, NW_OBS)
    observed_form_params['temperature'] = PHYS['temperature'] / (1 + Z)
    obs = np.asarray(
        form.evaluate(
            WL_OBS,
            0.5 * (LO + HI),
            observed_form_params,
            LO,
            HI,
            z_sys=0.0,
            wl_unit=u.um,
        )
    )
    np.testing.assert_allclose(rest, obs, rtol=1e-10)


def test_scale_is_observed_flux_at_norm_wav():
    """``scale`` is unchanged by the rest-frame convention."""
    for form in (Blackbody(), ModifiedBlackbody(), AttenuatedBlackbody()):
        out = _eval(form, np.array([NW_OBS]), NW_OBS, Z)
        assert out[0] == pytest.approx(PHYS['scale'], rel=1e-10), type(form).__name__


def test_attenuated_blackbody_extinction_is_at_rest_wavelength():
    """tau_v is the optical depth at *rest* lambda_ext (0.55 um), not observed."""
    form = AttenuatedBlackbody()  # lambda_ext = 0.55 um
    nw_rest = 1.0  # um
    wl_rest = 0.55
    wl = np.array([wl_rest * (1 + Z)])
    nw = nw_rest * (1 + Z)

    with_dust = _eval(form, wl, nw, Z)

    form_dustless = AttenuatedBlackbody()
    params = _params(form_dustless, nw)
    params['tau_v'] = 0.0
    no_dust = np.asarray(
        form_dustless.evaluate(
            jnp.asarray(wl), nw, params, LO, HI, z_sys=Z, wl_unit=u.um
        )
    )
    alpha, tau_v = PHYS['alpha'], PHYS['tau_v']
    expected = np.exp(-tau_v * ((wl_rest / 0.55) ** alpha - (nw_rest / 0.55) ** alpha))
    np.testing.assert_allclose(with_dust / no_dust, expected, rtol=1e-10)
