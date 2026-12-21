"""Tests for output parsing (unite.results)."""

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import QTable, Table
from jax import random
from numpyro.infer import Predictive

from unite import line, model, prior
from unite.continuum import (
    Bernstein,
    Chebyshev,
    ContinuumConfiguration,
    Legendre,
    Linear,
    Polynomial,
)
from unite.continuum.config import ContinuumRegion, ContShape, Scale
from unite.instrument.generic import SimpleDisperser
from unite.results import (
    _get_n_samples,
    count_parameters,
    freeze_from_samples,
    make_hdul,
    make_parameter_table,
    make_spectra_tables,
)
from unite.spectrum import Spectra, Spectrum

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_spectrum(name='test', npix=60):
    wavelength = np.linspace(6500, 6600, npix) * u.AA
    disperser = SimpleDisperser(wavelength=wavelength, R=3000.0, name=name)
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    sigma = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    line_flux = 50 * np.exp(-0.5 * ((wavelength.value - 6563.0) / sigma) ** 2)
    rng = np.random.default_rng(42)
    flux = (line_flux + 5.0 + rng.normal(0, 1, npix)) * flux_unit
    error = np.full(npix, 1.0) * flux_unit
    return Spectrum(
        low=low, high=high, flux=flux, error=error, disperser=disperser, name=name
    )


def _simple_lc():
    lc = line.LineConfiguration()
    lc.add_line(
        'Ha',
        6563.0 * u.AA,
        redshift=line.Redshift(prior=prior.Uniform(-0.005, 0.005)),
        fwhm_gauss=line.FWHM(prior=prior.Uniform(100, 1000)),
        flux=line.Flux(prior=prior.Uniform(0, 5)),
    )
    return lc


def _build_model(spectrum, lc, cc=None):
    spectra = Spectra([spectrum], redshift=0.0)
    spectra.prepare(lc, cc)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    return model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()


# ---------------------------------------------------------------------------
# Module-level fixtures (each model built once per module)
# ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def simple_setup():
    """Lines-only model with 4 predictive samples."""
    lc = _simple_lc()
    model_fn, args = _build_model(_make_spectrum(), lc)
    samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
    return samples, args


@pytest.fixture(scope='module')
def continuum_setup():
    """Lines + continuum model with 4 predictive samples."""
    lc = _simple_lc()
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=Linear()
    )
    model_fn, args = _build_model(_make_spectrum(), lc, cont)
    samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
    return samples, args


@pytest.fixture(scope='module')
def model_fn_args():
    """Return (model_fn, args) without samples, for count_parameters."""
    lc = _simple_lc()
    model_fn, args = _build_model(_make_spectrum(name='s'), lc)
    return model_fn, args


@pytest.fixture(scope='module')
def calib_param_setup():
    """Model with a FluxScale calibration parameter and 4 predictive samples."""
    from unite.instrument.base import FluxScale

    wavelength = np.linspace(6500, 6600, 60) * u.AA
    flux_scale_tok = FluxScale('test', prior=prior.Uniform(0.8, 1.2))
    disperser = SimpleDisperser(
        wavelength=wavelength, R=3000.0, name='test', flux_scale=flux_scale_tok
    )
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    sigma = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    line_flux = 50 * np.exp(-0.5 * ((wavelength.value - 6563.0) / sigma) ** 2)
    rng = np.random.default_rng(42)
    flux = (line_flux + 5.0 + rng.normal(0, 1, len(wavelength))) * flux_unit
    error = np.full(len(wavelength), 1.0) * flux_unit
    spec = Spectrum(
        low=low, high=high, flux=flux, error=error, disperser=disperser, name='calib'
    )
    lc = _simple_lc()
    model_fn, args = _build_model(spec, lc)
    samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
    return samples, args


@pytest.fixture(scope='module')
def continuum_scale_setup():
    """Lines + continuum model with continuum_scale computed, 4 samples."""
    lc = _simple_lc()
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=Linear()
    )
    spectra = Spectra([_make_spectrum(name='cs')], redshift=0.0)
    spectra.prepare(lc, cont)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
    return samples, args


@pytest.fixture(scope='module')
def two_region_setup():
    """Model with two non-adjacent continuum regions and 2 predictive samples."""
    wavelength = (
        np.concatenate([np.linspace(6480, 6540, 30), np.linspace(6580, 6640, 30)])
        * u.AA
    )
    wavelength = np.sort(wavelength)
    disperser = SimpleDisperser(wavelength=wavelength, R=3000.0, name='two_region')
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    spec = Spectrum(
        low=low,
        high=high,
        flux=np.ones(len(wavelength)) * 5.0 * flux_unit,
        error=np.ones(len(wavelength)) * flux_unit,
        disperser=disperser,
        name='two_region_spec',
    )
    lc = line.LineConfiguration()
    for name, center in [('Ha', 6510.0), ('Hb', 6610.0)]:
        lc.add_line(
            name,
            center * u.AA,
            redshift=line.Redshift(prior=prior.Fixed(0.0)),
            fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
            flux=line.Flux(prior=prior.Uniform(0, 5)),
        )
    cc = ContinuumConfiguration(
        [
            ContinuumRegion(6480.0 * u.AA, 6540.0 * u.AA, form=Linear()),
            ContinuumRegion(6580.0 * u.AA, 6640.0 * u.AA, form=Linear()),
        ]
    )
    spectra = Spectra([spec], redshift=0.0)
    spectra.prepare(lc, cc)
    spectra.compute_scales(spectra.prepared_line_config)
    model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    samples = Predictive(model_fn, num_samples=2)(random.PRNGKey(42), args)
    return samples, args


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


_PERCENTILES = np.array([0.16, 0.5, 0.84])


class TestMakeParameterTable:
    """Tests for make_parameter_table."""

    def test_full_mode(self, simple_setup):
        """Table has correct type, all parameter columns, row count, and metadata."""
        samples, args = simple_setup
        table = make_parameter_table(samples, args)
        assert isinstance(table, Table)
        assert len(table) == 4
        for pname in args.dependency_order:
            assert pname in table.colnames
        assert 'LFLXSCL' in table.meta
        assert 'ZSYS' in table.meta

    def test_percentiles_mode(self, simple_setup):
        """Percentile mode adds 'percentile' column with correct values."""
        samples, args = simple_setup
        table = make_parameter_table(samples, args, percentiles=_PERCENTILES)
        assert 'percentile' in table.colnames
        assert len(table) == 3
        assert np.allclose(table['percentile'], _PERCENTILES)
        for pname in args.dependency_order:
            assert pname in table.colnames


class TestMakeSpectraTables:
    """Tests for make_spectra_tables."""

    def test_full_mode(self, simple_setup):
        """Returns dict of one Table with correct columns and metadata."""
        samples, args = simple_setup
        tables = make_spectra_tables(samples, args)
        assert isinstance(tables, dict) and len(tables) == 1
        t = tables['test']
        assert isinstance(t, Table)
        for col in (
            'wavelength',
            'model_total',
            'observed_flux',
            'observed_error',
            'scaled_error',
        ):
            assert col in t.colnames
        assert 'SPECNAME' in t.meta
        assert 'NORMFAC' in t.meta

    def test_percentiles_mode(self, simple_setup):
        """Percentile mode: model_total has shape (n_pix, n_percentiles)."""
        samples, args = simple_setup
        t = make_spectra_tables(samples, args, percentiles=_PERCENTILES)['test']
        assert t['model_total'].shape == (len(t['wavelength']), 3)


class TestMakeHDUL:
    """Tests for make_hdul (lines-only model)."""

    def test_structure(self, simple_setup):
        """HDUList: Primary + PARAMETERS + spectrum = 3 HDUs with correct types."""
        samples, args = simple_setup
        hdul = make_hdul(samples, args)
        assert isinstance(hdul, fits.HDUList)
        assert len(hdul) == 3
        assert isinstance(hdul[0], fits.PrimaryHDU)
        assert 'ZSYS' in hdul[0].header
        assert hdul[1].name == 'PARAMETERS'
        assert isinstance(hdul[1], fits.BinTableHDU)
        assert isinstance(hdul[2], fits.BinTableHDU)


class TestMakeSpectraTablesReturnHdul:
    """Tests for make_spectra_tables(return_hdul=True)."""

    def test_returns_hdul(self, simple_setup):
        """return_hdul=True returns an HDUList."""
        samples, args = simple_setup
        result = make_spectra_tables(samples, args, return_hdul=True)
        assert isinstance(result, fits.HDUList)

    def test_structure(self, simple_setup):
        """HDUList: PrimaryHDU + one BinTableHDU per spectrum."""
        samples, args = simple_setup
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        assert isinstance(hdul[0], fits.PrimaryHDU)
        assert len(hdul) == 2  # primary + 1 spectrum
        assert isinstance(hdul[1], fits.BinTableHDU)

    def test_extension_names(self, simple_setup):
        """Extension names match spectrum names (upper-cased)."""
        samples, args = simple_setup
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        assert hdul[1].name == 'TEST'

    def test_columns_preserved(self, simple_setup):
        """BinTableHDU contains expected columns."""
        samples, args = simple_setup
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        colnames = [col.name for col in hdul[1].columns]
        for col in (
            'wavelength',
            'model_total',
            'observed_flux',
            'observed_error',
            'scaled_error',
        ):
            assert col in colnames

    def test_percentiles_mode(self, simple_setup):
        """return_hdul=True works with percentiles."""
        samples, args = simple_setup
        hdul = make_spectra_tables(
            samples, args, percentiles=_PERCENTILES, return_hdul=True
        )
        assert isinstance(hdul, fits.HDUList)
        assert len(hdul) == 2

    def test_default_returns_dict(self, simple_setup):
        """Default (return_hdul=False) still returns a dict."""
        samples, args = simple_setup
        result = make_spectra_tables(samples, args)
        assert isinstance(result, dict)

    def test_multiple_spectra(self, two_region_setup):
        """One BinTableHDU per spectrum when multiple spectra present."""
        samples, args = two_region_setup
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        assert len(hdul) == 2  # primary + 1 spectrum
        assert hdul[1].name == 'TWO_REGION_SPEC'


class TestRestEquivalentWidths:
    """Tests for rest equivalent width columns in make_parameter_table."""

    def test_rew_basic(self, continuum_setup):
        """REW column present, has unit, correct length, all finite."""
        samples, args = continuum_setup
        table = make_parameter_table(samples, args)
        assert 'rew_Ha' in table.colnames
        assert table['rew_Ha'].unit is not None
        assert len(table['rew_Ha']) == 4
        assert np.all(np.isfinite(np.asarray(table['rew_Ha'])))

    def test_rew_percentiles_mode(self, continuum_setup):
        """REW present in percentile mode with correct shape."""
        samples, args = continuum_setup
        table = make_parameter_table(samples, args, percentiles=_PERCENTILES)
        assert 'rew_Ha' in table.colnames
        assert len(table['rew_Ha']) == 3
        assert 'percentile' in table.colnames

    def test_no_rew_without_continuum(self, simple_setup):
        """No REW columns when no continuum is configured."""
        samples, args = simple_setup
        table = make_parameter_table(samples, args)
        assert not any(col.startswith('rew_') for col in table.colnames)


@pytest.mark.parametrize(
    'form',
    [Polynomial(degree=2), Chebyshev(order=2), Legendre(order=2), Bernstein(degree=3)],
    ids=['Polynomial', 'Chebyshev', 'Legendre', 'Bernstein'],
)
class TestPolynomialFamilyContinuumREW:
    """Regression tests for GH #21.

    Polynomial-family continuum forms (``Polynomial``, ``Chebyshev``,
    ``Legendre``, ``Bernstein``) route through ``_gaussian_convolve_poly``.
    Two independent bugs were found there:

    1. ``_compute_rew_columns`` evaluates ``form.evaluate`` with parameters
       vectorized as ``(n_samples,)`` arrays (not scalars), which used to
       stack into a 2-D coefficient array and crash the einsum inside
       ``_gaussian_convolve_poly`` (fixed by vmapping in ``_cont_at_point``).
    2. ``evaluate_model`` (used by ``make_spectra_tables``/``make_hdul``)
       calls ``form.evaluate`` with a *pointwise* per-pixel ``lsf_fwhm``
       array. ``_gaussian_convolve_poly``'s ``lax.scan`` initialized its
       carry as a Python scalar, which crashed for any polynomial degree
       high enough to trigger the scan (degree/order >= 2).
    """

    @pytest.fixture
    def setup(self, form):
        lc = _simple_lc()
        cont = ContinuumConfiguration.from_lines(
            lc.centers, width=30_000 * u.km / u.s, form=form
        )
        model_fn, args = _build_model(_make_spectrum(), lc, cont)
        samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
        return samples, args

    def test_rew_basic(self, setup):
        """REW column present, correct length, all finite (no crash)."""
        samples, args = setup
        table = make_parameter_table(samples, args)
        assert 'rew_Ha' in table.colnames
        assert len(table['rew_Ha']) == 4
        assert np.all(np.isfinite(np.asarray(table['rew_Ha'])))

    def test_rew_percentiles_mode(self, setup):
        """REW present in percentile mode with correct shape (no crash)."""
        samples, args = setup
        table = make_parameter_table(samples, args, percentiles=_PERCENTILES)
        assert 'rew_Ha' in table.colnames
        assert len(table['rew_Ha']) == 3
        assert np.all(np.isfinite(np.asarray(table['rew_Ha'])))

    def test_spectra_tables_basic(self, setup):
        """make_spectra_tables (pointwise per-pixel lsf_fwhm) does not crash."""
        samples, args = setup
        tables = make_spectra_tables(samples, args)
        table = tables['test']
        assert np.all(np.isfinite(np.asarray(table['model_total'])))


class TestMakeHDULWithContinuum:
    """Tests for make_hdul with continuum."""

    def test_continuum_header_keys(self, continuum_scale_setup):
        """LFLXSCL, LFLXUNT, CNTSCL, CNTUNT appear in the primary header."""
        samples, args = continuum_scale_setup
        hdul = make_hdul(samples, args)
        for key in ('LFLXSCL', 'LFLXUNT', 'CNTSCL', 'CNTUNT'):
            assert key in hdul[0].header
        assert len(hdul) == 3


class TestMakeSpectraTablesWithContinuum:
    """make_spectra_tables with continuum (summary and full modes)."""

    def _get_cont_cols(self, t):
        known = {
            'wavelength',
            'model_total',
            'Ha',
            'observed_flux',
            'observed_error',
            'scaled_error',
        }
        return [c for c in t.colnames if c not in known]

    def test_percentiles_mode(self, continuum_setup):
        """Percentile mode: continuum columns have shape (n_pix, 3)."""
        samples, args = continuum_setup
        t = make_spectra_tables(samples, args, percentiles=_PERCENTILES)['test']
        cont_cols = self._get_cont_cols(t)
        assert len(cont_cols) > 0
        for col in cont_cols:
            assert t[col].shape[1] == 3

    def test_full_mode(self, continuum_setup):
        """Full mode: continuum columns have shape (n_pix, n_samples)."""
        samples, args = continuum_setup
        t = make_spectra_tables(samples, args, percentiles=None)['test']
        cont_cols = self._get_cont_cols(t)
        assert len(cont_cols) > 0
        for col in cont_cols:
            assert t[col].shape[1] == 4


class TestInsertNan:
    """Tests for make_spectra_tables with insert_nan=True."""

    def test_insert_nan(self, two_region_setup):
        """With two regions: insert_nan=True adds NaN separator rows."""
        samples, args = two_region_setup
        tables_without = make_spectra_tables(samples, args, insert_nan=False)
        tables_with = make_spectra_tables(samples, args, insert_nan=True)
        assert len(tables_with['two_region_spec']) > len(
            tables_without['two_region_spec']
        )
        model_vals = np.asarray(tables_with['two_region_spec']['model_total'])
        assert np.any(np.isnan(model_vals))


class TestGetNSamples:
    """Tests for _get_n_samples helper."""

    def test_empty_returns_1(self):
        assert _get_n_samples({}) == 1

    def test_non_empty_returns_shape(self):
        assert _get_n_samples({'x': np.ones(7)}) == 7


class TestInstrumentGroupInParameterTable:
    """Calibration parameters appear in the parameter table."""

    def test_instrument_param_in_table(self, calib_param_setup):
        samples, args = calib_param_setup
        table = make_parameter_table(samples, args)
        assert any('flux_scale' in col for col in table.colnames)


class TestCountParameters:
    """Tests for count_parameters."""

    def test_count_free_params(self, model_fn_args):
        """Ha has 3 free params (z, fwhm_gauss, flux); count matches."""
        model_fn, args = model_fn_args
        n = count_parameters(model_fn, args)
        assert isinstance(n, int) and n == 3


class TestFixedParamPercentiles:
    """Fixed prior params handled correctly in percentile mode."""

    def test_fixed_constant_across_percentiles(self, two_region_setup):
        """Fixed params have identical value for all percentile rows."""
        samples, args = two_region_setup
        table = make_parameter_table(samples, args, percentiles=_PERCENTILES)
        assert len(table) == 3
        for pname in args.dependency_order:
            p = args.all_priors[pname]
            if isinstance(p, prior.Fixed):
                vals = np.asarray(table[pname])
                assert np.all(vals == vals[0]), f'{pname} should be constant'


# ---------------------------------------------------------------------------
# REW accuracy tests with fully-determined (Fixed prior) models
# ---------------------------------------------------------------------------


def _make_rew_spectrum(npix=500):
    """High-resolution flat-continuum spectrum centred on Ha at z=0."""
    wavelength = np.linspace(6400, 6700, npix) * u.AA
    disperser = SimpleDisperser(wavelength=wavelength, R=5000.0, name='rew')
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    sigma = 5.0 / (2 * np.sqrt(2 * np.log(2)))
    line_flux = 50 * np.exp(-0.5 * ((wavelength.value - 6563.0) / sigma) ** 2)
    flux = (line_flux + 10.0) * flux_unit
    error = np.full(npix, 1.0) * flux_unit
    return Spectrum(
        low=low, high=high, flux=flux, error=error, disperser=disperser, name='rew'
    )


@pytest.fixture(scope='module')
def emission_rew_setup():
    """Deterministic emission model: known flux and flat continuum, z=0."""
    lc = line.LineConfiguration()
    lc.add_line(
        'Ha',
        6563.0 * u.AA,
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
        flux=line.Flux(prior=prior.Fixed(1.0)),
    )
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=Linear()
    )
    # Override continuum priors: flat at scale=1, angle=0.
    for region in cont:
        region.params['scale'] = Scale(prior=prior.Fixed(1.0))
        region.params['angle'] = ContShape(prior=prior.Fixed(0.0))
    spec = _make_rew_spectrum()
    spectra = Spectra([spec], redshift=0.0)
    spectra.prepare(lc, cont)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    _model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    return args


@pytest.fixture(scope='module')
def polynomial_emission_rew_setup():
    """Deterministic emission model with a flat *Polynomial* continuum, z=0.

    Same as ``emission_rew_setup`` but uses ``Polynomial(degree=2)`` with
    ``c1=c2=0`` (still flat at ``scale=1``) instead of ``Linear``, so it
    exercises the ``_gaussian_convolve_poly`` codepath that GH #21 reported
    as broken.
    """
    lc = line.LineConfiguration()
    lc.add_line(
        'Ha',
        6563.0 * u.AA,
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
        flux=line.Flux(prior=prior.Fixed(1.0)),
    )
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=Polynomial(degree=2)
    )
    # Override continuum priors: flat at scale=1, c1=c2=0.
    for region in cont:
        region.params['scale'] = Scale(prior=prior.Fixed(1.0))
        region.params['c1'] = ContShape(prior=prior.Fixed(0.0))
        region.params['c2'] = ContShape(prior=prior.Fixed(0.0))
    spec = _make_rew_spectrum()
    spectra = Spectra([spec], redshift=0.0)
    spectra.prepare(lc, cont)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    _model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    return args


@pytest.fixture(scope='module')
def absorption_rew_setup():
    """Deterministic absorption model: known tau on flat continuum, z=0."""
    from unite.line.config import Tau
    from unite.line.library import Gaussian

    lc = line.LineConfiguration()
    # Need an emission line for compute_scales to work.
    lc.add_line(
        'Ha',
        6563.0 * u.AA,
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
        flux=line.Flux(prior=prior.Fixed(1.0)),
    )
    lc.add_line(
        'HI_abs',
        6563.0 * u.AA,
        profile=Gaussian(),
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
        tau=Tau(prior=prior.Fixed(2.0)),
    )
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=Linear()
    )
    for region in cont:
        region.params['scale'] = Scale(prior=prior.Fixed(1.0))
        region.params['angle'] = ContShape(prior=prior.Fixed(0.0))
    spec = _make_rew_spectrum()
    spectra = Spectra([spec], redshift=0.0)
    spectra.prepare(lc, cont)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    _model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    return args


class TestREWAccuracy:
    """Verify REW values against analytic expectations."""

    def test_emission_rew_value(self, emission_rew_setup):
        """Emission REW = flux / continuum at z=0.

        With scale=1 (un-scaled), cont_physical = 1 * cont_scale.
        flux_physical = 1 * line_flux_scale.
        REW = line_flux_scale / (cont_scale * 1.0) at z=0.
        """
        args = emission_rew_setup
        from unite.results import _compute_rew_columns

        rew_cols = _compute_rew_columns({}, args)
        assert 'rew_Ha' in rew_cols
        rew = rew_cols['rew_Ha']
        # Expected: flux_physical / cont_physical = line_flux_scale / cont_scale
        expected = args.line_flux_scales[0] / args.continuum_scales[0]
        np.testing.assert_allclose(rew, expected, rtol=1e-4)

    def test_polynomial_emission_rew_value(self, polynomial_emission_rew_setup):
        """Same as test_emission_rew_value, but with a Polynomial continuum.

        Regression test for GH #21: with a single Fixed-prior sample
        (n_samples=1), ``_compute_rew_columns`` used to crash inside
        ``_gaussian_convolve_poly`` because the per-sample parameter arrays
        it builds are never true scalars. The expected REW is identical to
        the Linear case since the polynomial continuum is flat.
        """
        args = polynomial_emission_rew_setup
        from unite.results import _compute_rew_columns

        rew_cols = _compute_rew_columns({}, args)
        assert 'rew_Ha' in rew_cols
        rew = rew_cols['rew_Ha']
        expected = args.line_flux_scales[0] / args.continuum_scales[0]
        np.testing.assert_allclose(rew, expected, rtol=1e-4)

    def test_absorption_rew_negative(self, absorption_rew_setup):
        """Absorption REW should be negative (flux is removed)."""
        args = absorption_rew_setup
        from unite.results import _compute_rew_columns

        rew_cols = _compute_rew_columns({}, args)
        assert 'rew_HI_abs' in rew_cols
        rew = rew_cols['rew_HI_abs']
        assert np.all(rew < 0), f'Absorption REW should be negative, got {rew}'

    def test_absorption_rew_appears_in_table(self, absorption_rew_setup):
        """Absorption REW appears in parameter table."""
        args = absorption_rew_setup
        table = make_parameter_table({}, args)
        assert 'rew_HI_abs' in table.colnames
        assert table['rew_HI_abs'].unit is not None

    def test_absorption_rew_magnitude(self, absorption_rew_setup):
        """Absorption REW magnitude is physical: non-zero, finite, order-of-AA.

        tau=2 is the peak optical depth (T≈13% at line center).  For a
        Gaussian with FWHM=300 km/s (sigma≈2.79 AA) at 6563 AA, the
        weak-limit REW ≈ -tau_0/phi_center ≈ -14 AA; the actual REW is
        smaller in magnitude (curve-of-growth saturation), so we expect
        roughly -1 to -15 AA.
        """
        args = absorption_rew_setup
        from unite.results import _compute_rew_columns

        rew_cols = _compute_rew_columns({}, args)
        rew = rew_cols['rew_HI_abs']
        assert np.all(np.isfinite(rew))
        assert np.all(np.abs(rew) > 0.1)  # not negligibly small
        assert np.all(np.abs(rew) < 100)  # not unphysically large

    def test_absorption_line_in_spectra_table(self, absorption_rew_setup):
        """Absorption line appears as a regular (negative) column in spectra tables."""
        args = absorption_rew_setup
        tables = make_spectra_tables({}, args)
        t = tables['rew']
        # Absorption line appears under its label, not as trans_*.
        assert 'HI_abs' in t.colnames
        assert 'trans_HI_abs' not in t.colnames
        delta_vals = np.asarray(t['HI_abs'])
        # Should be non-positive (flux removed).
        assert np.all(delta_vals <= 0)

    def test_absorption_rew_in_percentile_mode(self, absorption_rew_setup):
        """Absorption REW column appears in parameter table in percentile mode."""
        args = absorption_rew_setup
        table = make_parameter_table({}, args, percentiles=np.array([0.16, 0.5, 0.84]))
        assert 'rew_HI_abs' in table.colnames
        assert len(table['rew_HI_abs']) == 3
        assert np.all(np.isfinite(np.asarray(table['rew_HI_abs'])))


# ---------------------------------------------------------------------------
# Absorber REW against an analytic oracle, with multiple spectra
# ---------------------------------------------------------------------------

_ABS_Z = 3.3
_ABS_REST = 8500.0  # Angstrom
_ABS_FWHM_KMS = 300.0
_ABS_TAU = 1.0
_UNIT_17 = u.Unit('1e-17 erg / (s cm2 um)')
_UNIT_16 = u.Unit('1e-16 erg / (s cm2 um)')


def _abs_spectrum(name, npix, unit, flux_scale):
    """Resolved (R=1e5) spectrum around the redshifted absorber."""
    from unite.instrument import FluxScale

    centre_um = _ABS_REST * (1 + _ABS_Z) * 1e-4
    wavelength = np.linspace(centre_um - 0.06, centre_um + 0.06, npix) * u.um
    disperser = SimpleDisperser(
        wavelength=wavelength,
        R=1e5,
        name=name,
        flux_scale=FluxScale(prior=prior.Fixed(flux_scale)),
    )
    half = 0.5 * np.gradient(wavelength)
    return Spectrum(
        low=wavelength - half,
        high=wavelength + half,
        flux=np.full(npix, 5.0) * unit,
        error=np.ones(npix) * unit,
        disperser=disperser,
        name=name,
    )


def _abs_rew_args(form, finest_first, finest_flux_scale):
    """Absorber-only model on two spectra with different flux units.

    The finest spectrum carries ``finest_flux_scale`` and a different flux
    unit from the other one.  ``finest_first`` selects whether it is spectrum 0.
    """
    from unite.continuum import BSpline
    from unite.line.config import Tau
    from unite.line.library import Gaussian

    fine = _abs_spectrum('fine', 600, _UNIT_16, finest_flux_scale)
    coarse = _abs_spectrum('coarse', 300, _UNIT_17, 1.0)
    lc = line.LineConfiguration()
    lc.add_line(
        'A',
        _ABS_REST * u.AA,
        profile=Gaussian(),
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(_ABS_FWHM_KMS)),
        tau=Tau(prior=prior.Fixed(_ABS_TAU)),
    )
    cont_form = (
        BSpline(knots=[8450, 8500, 8550] * u.AA) if form == 'bspline' else Linear()
    )
    cc = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=cont_form
    )
    for region in cc:
        region.params['scale'] = Scale(prior=prior.Fixed(1.0))
        if form == 'bspline':
            for i in range(1, region.form.n_basis):
                region.params[f'coeff_{i}'] = ContShape(prior=prior.Fixed(1.0))
        else:
            region.params['angle'] = ContShape(prior=prior.Fixed(0.0))
    spectra = Spectra(
        [fine, coarse] if finest_first else [coarse, fine], redshift=_ABS_Z
    )
    spectra.prepare(lc, cc)
    spectra.line_scale = 5e-17 * u.erg / (u.s * u.cm**2)
    spectra.continuum_scale = 50e-17 * u.erg / (u.s * u.cm**2 * u.um)
    _, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    # The regression only bites if the spectra really are in different units.
    assert args.spectra[0].flux_unit != args.spectra[1].flux_unit
    return args


def _abs_rew_oracle():
    """Closed-form rest REW (Angstrom) of a resolved Gaussian absorber."""
    from scipy.integrate import quad

    lam0 = _ABS_REST * (1 + _ABS_Z)
    fwhm = lam0 * _ABS_FWHM_KMS / 299792.458
    k = 4 * np.log(2) / fwhm**2
    integral, _ = quad(
        lambda x: np.expm1(-_ABS_TAU * np.exp(-k * x * x)), -20 * fwhm, 20 * fwhm
    )
    return integral / (1 + _ABS_Z)


class TestAbsorberREWMultiSpectrum:
    """Absorber REW must not depend on spectrum order, units or ``FluxScale``."""

    @pytest.mark.parametrize('form', ['linear', 'bspline'])
    @pytest.mark.parametrize('finest_first', [True, False])
    @pytest.mark.parametrize('finest_flux_scale', [1.0, 0.85])
    def test_matches_analytic_rew(self, form, finest_first, finest_flux_scale):
        from unite.results import _compute_rew_columns

        args = _abs_rew_args(form, finest_first, finest_flux_scale)
        rew = _compute_rew_columns({}, args)['rew_A']
        rew_aa = (np.asarray(rew) * args.canonical_unit).to(u.AA).value
        np.testing.assert_allclose(rew_aa, _abs_rew_oracle(), rtol=2e-2)


# ---------------------------------------------------------------------------
# Optical depth profile columns in spectra tables
# ---------------------------------------------------------------------------


class TestOpticalDepthProfiles:
    """od_{label} columns in make_spectra_tables for absorption lines."""

    def test_od_column_present(self, absorption_rew_setup):
        """od_HI_abs column is present, dimensionless, and non-negative."""
        args = absorption_rew_setup
        tables = make_spectra_tables({}, args)
        t = tables['rew']
        assert 'od_HI_abs' in t.colnames
        od = np.asarray(t['od_HI_abs'])
        assert np.all(od >= 0)
        # Should have no flux unit attached (dimensionless).
        col = t['od_HI_abs']
        assert not hasattr(col, 'unit') or col.unit in (None, u.dimensionless_unscaled)

    def test_od_column_absent_for_emission_only(self, simple_setup):
        """No od_ columns when the model has only emission lines."""
        samples, args = simple_setup
        tables = make_spectra_tables(samples, args)
        t = tables['test']
        assert not any(col.startswith('od_') for col in t.colnames)

    def test_od_column_percentiles_mode(self, absorption_rew_setup):
        """od_HI_abs has shape (n_pix, n_percentiles) in percentile mode."""
        args = absorption_rew_setup
        percentiles = np.array([0.16, 0.5, 0.84])
        tables = make_spectra_tables({}, args, percentiles=percentiles)
        t = tables['rew']
        assert 'od_HI_abs' in t.colnames
        assert t['od_HI_abs'].shape[1] == 3

    def test_od_column_peaks_near_line_center(self, absorption_rew_setup):
        """Optical depth profile peaks near the absorption line centre."""
        args = absorption_rew_setup
        tables = make_spectra_tables({}, args)
        t = tables['rew']
        wl = np.asarray(t['wavelength'])
        od = np.asarray(t['od_HI_abs'])  # (n_pix, 1) — single Fixed sample
        peak_idx = np.argmax(od[:, 0])
        # Line is at 6563 AA; peak should be within 5 AA.
        assert abs(wl[peak_idx] - 6563.0) < 5.0


# ---------------------------------------------------------------------------
# Unit preservation in FITS HDUs
# ---------------------------------------------------------------------------


class TestUnitPreservation:
    """Units are preserved in FITS HDUs via TUNITn keywords."""

    def test_return_hdul_tunit_keywords(self, simple_setup):
        """make_spectra_tables(return_hdul=True) writes TUNITn keywords in the header."""
        samples, args = simple_setup
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        tunit_keys = [k for k in hdul[1].header if k.startswith('TUNIT')]
        assert len(tunit_keys) > 0, 'No TUNITn keywords found — units were not written'

    def test_return_hdul_units_roundtrip(self, simple_setup):
        """Units survive QTable.read() through make_spectra_tables(return_hdul=True)."""
        samples, args = simple_setup
        t_ref = make_spectra_tables(samples, args)['test']
        hdul = make_spectra_tables(samples, args, return_hdul=True)
        qt = QTable.read(hdul, hdu=1)
        assert qt['wavelength'].unit == t_ref['wavelength'].unit
        assert qt['observed_flux'].unit == t_ref['observed_flux'].unit
        assert qt['model_total'].unit == t_ref['model_total'].unit

    def test_make_hdul_spectra_units_roundtrip(self, simple_setup):
        """Units survive QTable.read() on the spectra HDU from make_hdul."""
        samples, args = simple_setup
        t_ref = make_spectra_tables(samples, args)['test']
        hdul = make_hdul(samples, args)
        qt = QTable.read(hdul, hdu=2)  # HDU 0=primary, 1=parameters, 2=spectrum
        assert qt['wavelength'].unit == t_ref['wavelength'].unit
        assert qt['observed_flux'].unit == t_ref['observed_flux'].unit

    def test_make_hdul_parameters_units_roundtrip(self, simple_setup):
        """Flux parameter columns carry units after QTable.read() on the PARAMETERS HDU."""
        samples, args = simple_setup
        t_ref = make_parameter_table(samples, args)
        hdul = make_hdul(samples, args)
        qt = QTable.read(hdul, hdu=1)
        flux_cols = [c for c in t_ref.colnames if c.startswith('flux_')]
        assert flux_cols, 'No flux_ columns found in parameter table'
        for col in flux_cols:
            assert qt[col].unit == t_ref[col].unit


# ---------------------------------------------------------------------------
# Fixed prior referencing a sampled parameter (ref: expression)
# ---------------------------------------------------------------------------

_FIXED_REF_RATIO = 0.23907


@pytest.fixture(scope='module')
def fixed_ref_setup():
    """Two-line model where child flux = Fixed(parent_flux * ratio)."""
    z_tok = line.Redshift('z', prior=prior.Uniform(-0.005, 0.005))
    fwhm_tok = line.FWHM('fwhm', prior=prior.Uniform(100, 1000))
    flux_parent = line.Flux('flux_parent', prior=prior.Uniform(0.0, 1.0))
    flux_child = line.Flux(
        'flux_child', prior=prior.Fixed(flux_parent * _FIXED_REF_RATIO)
    )

    lc = line.LineConfiguration()
    lc.add_line(
        'line_parent',
        5266.27 * u.AA,
        redshift=z_tok,
        fwhm_gauss=fwhm_tok,
        flux=flux_parent,
    )
    lc.add_line(
        'line_child',
        5364.35 * u.AA,
        redshift=z_tok,
        fwhm_gauss=fwhm_tok,
        flux=flux_child,
    )

    wavelength = np.linspace(5200, 5450, 80) * u.AA
    disperser = SimpleDisperser(wavelength=wavelength, R=3000.0, name='s')
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    rng = np.random.default_rng(7)
    flux = (5.0 + rng.normal(0, 1, 80)) * flux_unit
    error = np.full(80, 1.0) * flux_unit
    spectrum = Spectrum(
        low=low, high=high, flux=flux, error=error, disperser=disperser, name='s'
    )

    spectra = Spectra([spectrum], redshift=0.0)
    spectra.prepare(lc)
    spectra.compute_scales(spectra.prepared_line_config)
    model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, None, spectra
    ).build()
    samples = Predictive(model_fn, num_samples=4)(random.PRNGKey(0), args)
    return samples, args


class TestFixedRefParam:
    """make_parameter_table must not raise when a Fixed flux prior uses a ref: expression."""

    def test_make_parameter_table_no_error(self, fixed_ref_setup):
        """make_parameter_table must not raise KeyError for Fixed(ref:) flux."""
        samples, args = fixed_ref_setup
        tbl = make_parameter_table(samples, args)
        assert 'flux_flux_parent' in tbl.colnames
        assert 'flux_flux_child' in tbl.colnames

    def test_child_values_match_ratio(self, fixed_ref_setup):
        """Child flux column must equal parent flux column times the fixed ratio."""
        samples, args = fixed_ref_setup
        tbl = make_parameter_table(samples, args)
        parent_vals = np.asarray(tbl['flux_flux_parent'])
        child_vals = np.asarray(tbl['flux_flux_child'])
        np.testing.assert_allclose(
            child_vals, parent_vals * _FIXED_REF_RATIO, rtol=1e-6
        )

    def test_make_parameter_table_percentiles_no_error(self, fixed_ref_setup):
        """Percentile mode must also work for Fixed(ref:) flux."""
        samples, args = fixed_ref_setup
        tbl = make_parameter_table(
            samples, args, percentiles=np.array([0.16, 0.5, 0.84])
        )
        assert len(tbl) == 3
        parent_vals = np.asarray(tbl['flux_flux_parent'])
        child_vals = np.asarray(tbl['flux_flux_child'])
        np.testing.assert_allclose(
            child_vals, parent_vals * _FIXED_REF_RATIO, rtol=1e-6
        )


# ---------------------------------------------------------------------------
# freeze_from_samples tests
# ---------------------------------------------------------------------------


class TestFreezeFromSamples:
    """Tests for freeze_from_samples."""

    def test_returns_fixed_priors(self, simple_setup):
        """All returned values must be Fixed instances."""
        from unite.prior import Fixed

        samples, args = simple_setup
        frozen = freeze_from_samples(samples, args)
        assert all(isinstance(v, Fixed) for v in frozen.values())

    def test_includes_already_fixed(self, continuum_setup):
        """norm_wav_a is Fixed in default Linear config; must appear in frozen."""
        samples, args = continuum_setup
        frozen = freeze_from_samples(samples, args)
        assert 'norm_wav_a' in frozen
        # Value must equal the original fixed constant, not a sample statistic.
        from unite.prior import Fixed

        orig = args.all_priors['norm_wav_a']
        assert isinstance(orig, Fixed)
        np.testing.assert_allclose(
            frozen['norm_wav_a'].resolved_value({}),
            float(orig.resolved_value({})),
            rtol=1e-9,
        )

    def test_contains_all_params(self, simple_setup):
        """Frozen dict must contain every parameter in dependency_order."""
        samples, args = simple_setup
        frozen = freeze_from_samples(samples, args)
        for pname in args.dependency_order:
            assert pname in frozen

    def test_central_value_is_median(self, simple_setup):
        """Default cenfunc=np.median — free params must equal the median."""
        from unite.prior import Fixed

        samples, args = simple_setup
        frozen = freeze_from_samples(samples, args)
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue  # literal Fixed — value is the constant, not from samples
            expected = float(np.median(samples[pname]))
            np.testing.assert_allclose(fp.resolved_value({}), expected, rtol=1e-6)

    def test_cenfunc_mean_string(self, simple_setup):
        """cenfunc='mean' — free params must equal the mean."""
        from unite.prior import Fixed

        samples, args = simple_setup
        frozen = freeze_from_samples(samples, args, cenfunc='mean')
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue  # literal Fixed — value is the constant, not from samples
            expected = float(np.mean(samples[pname]))
            np.testing.assert_allclose(fp.resolved_value({}), expected, rtol=1e-6)

    def test_cenfunc_callable_mean(self, simple_setup):
        """cenfunc=np.mean (callable) produces coordinate-wise means."""
        from unite.prior import Fixed

        samples, args = simple_setup
        frozen = freeze_from_samples(samples, args, cenfunc=np.mean)
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue
            expected = float(np.mean(samples[pname]))
            np.testing.assert_allclose(fp.resolved_value({}), expected, rtol=1e-6)

    def test_cenfunc_map(self, simple_setup):
        """cenfunc='map' selects the sample with the highest log_prob."""
        from unite.prior import Fixed

        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        fake_log_prob = np.random.default_rng(1).standard_normal(n)
        s = dict(samples)
        s['log_prob'] = fake_log_prob
        best_idx = int(np.argmax(fake_log_prob))
        frozen = freeze_from_samples(s, args, cenfunc='map')
        assert all(isinstance(v, Fixed) for v in frozen.values())
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue
            np.testing.assert_allclose(
                fp.resolved_value({}), float(samples[pname][best_idx]), rtol=1e-6
            )

    def test_cenfunc_mle(self, simple_setup):
        """cenfunc='mle' selects the sample with the highest log_likelihood."""
        from unite.prior import Fixed

        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        fake_ll = np.random.default_rng(2).standard_normal(n)
        s = dict(samples)
        s['log_likelihood'] = fake_ll
        best_idx = int(np.argmax(fake_ll))
        frozen = freeze_from_samples(s, args, cenfunc='mle')
        assert all(isinstance(v, Fixed) for v in frozen.values())
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue
            np.testing.assert_allclose(
                fp.resolved_value({}), float(samples[pname][best_idx]), rtol=1e-6
            )

    def test_cenfunc_map_missing_log_prob(self, simple_setup):
        """cenfunc='map' raises ValueError when log_prob is absent."""
        samples, args = simple_setup
        with pytest.raises(ValueError, match='log_prob'):
            freeze_from_samples(samples, args, cenfunc='map')

    def test_cenfunc_mle_missing_log_likelihood(self, simple_setup):
        """cenfunc='mle' raises ValueError when log_likelihood is absent."""
        samples, args = simple_setup
        with pytest.raises(ValueError, match='log_likelihood'):
            freeze_from_samples(samples, args, cenfunc='mle')

    def test_cenfunc_unknown_string(self, simple_setup):
        """An unrecognised cenfunc string raises ValueError."""
        samples, args = simple_setup
        with pytest.raises(ValueError, match='Unknown cenfunc'):
            freeze_from_samples(samples, args, cenfunc='bogus')

    def test_cenfunc_callable_argmax(self, simple_setup):
        """cenfunc callable that picks a fixed index produces valid Fixed priors."""
        from unite.prior import Fixed

        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        fake_log_prob = np.random.default_rng(0).standard_normal(n)
        best_idx = int(np.argmax(fake_log_prob))
        frozen = freeze_from_samples(samples, args, cenfunc=lambda x: x[best_idx])
        assert all(isinstance(v, Fixed) for v in frozen.values())
        for pname, fp in frozen.items():
            if isinstance(args.all_priors[pname], Fixed):
                continue
            np.testing.assert_allclose(
                fp.resolved_value({}), float(samples[pname][best_idx]), rtol=1e-6
            )


class TestLogProbColumns:
    """log_prob and log_likelihood columns in make_parameter_table."""

    def test_log_prob_all_samples(self, simple_setup):
        """log_prob column is added when present in samples."""
        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        s = dict(samples)
        s['log_prob'] = np.linspace(-10, -1, n)
        table = make_parameter_table(s, args)
        assert 'log_prob' in table.colnames
        np.testing.assert_array_equal(table['log_prob'], s['log_prob'])

    def test_log_prob_absent_when_not_in_samples(self, simple_setup):
        """log_prob column is not added when key absent from samples."""
        samples, args = simple_setup
        table = make_parameter_table(dict(samples), args)
        assert 'log_prob' not in table.colnames

    def test_log_likelihood_all_samples(self, simple_setup):
        """log_likelihood column is added when present in samples."""
        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        s = dict(samples)
        s['log_likelihood'] = np.linspace(-50, -5, n)
        table = make_parameter_table(s, args)
        assert 'log_likelihood' in table.colnames
        np.testing.assert_array_equal(table['log_likelihood'], s['log_likelihood'])

    def test_log_prob_percentiles(self, simple_setup):
        """Percentiles of log_prob are added in percentile mode."""
        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        s = dict(samples)
        lp = np.linspace(-10, -1, n)
        s['log_prob'] = lp
        pct = np.array([0.16, 0.5, 0.84])
        table = make_parameter_table(s, args, percentiles=pct)
        assert 'log_prob' in table.colnames
        expected = np.percentile(lp, pct * 100)
        np.testing.assert_allclose(table['log_prob'], expected, rtol=1e-6)

    def test_both_log_columns_present(self, simple_setup):
        """Both log_prob and log_likelihood appear when both are in samples."""
        samples, args = simple_setup
        n = len(next(iter(samples.values())))
        s = dict(samples)
        s['log_prob'] = np.zeros(n)
        s['log_likelihood'] = np.zeros(n)
        table = make_parameter_table(s, args)
        assert 'log_prob' in table.colnames
        assert 'log_likelihood' in table.colnames


@pytest.fixture(scope='module')
def dla_emission_rew_setup():
    """Emission line on a ``DLAPowerLaw`` continuum at z_sys=2.

    ``DLAPowerLaw.evaluate`` is the one continuum form whose output depends on
    ``z_sys`` (rest wavelength = ``obs / (1 + z_sys + redshift)``).  The line
    sits at rest 1225 AA, close to Lyman-alpha, so the continuum is strongly
    suppressed with the correct ``z_sys`` but nearly unabsorbed with
    ``z_sys=0``.
    """
    from unite.continuum import DLAPowerLaw

    z_sys = 2.0
    wavelength = np.linspace(3550, 4000, 600) * u.AA
    disperser = SimpleDisperser(wavelength=wavelength, R=5000.0, name='dla')
    low = wavelength - 0.5 * np.gradient(wavelength)
    high = wavelength + 0.5 * np.gradient(wavelength)
    flux_unit = u.Unit('1e-17 erg / (s cm2 AA)')
    sigma = 4.0 / (2 * np.sqrt(2 * np.log(2)))
    line_flux = 20 * np.exp(-0.5 * ((wavelength.value - 3675.0) / sigma) ** 2)
    spec = Spectrum(
        low=low,
        high=high,
        flux=(line_flux + 5.0) * flux_unit,
        error=np.full(wavelength.size, 1.0) * flux_unit,
        disperser=disperser,
        name='dla',
    )
    lc = line.LineConfiguration()
    lc.add_line(
        'LyaWing',
        1225.0 * u.AA,
        redshift=line.Redshift(prior=prior.Fixed(0.0)),
        fwhm_gauss=line.FWHM(prior=prior.Fixed(300.0)),
        flux=line.Flux(prior=prior.Fixed(1.0)),
    )
    cont = ContinuumConfiguration.from_lines(
        lc.centers, width=30_000 * u.km / u.s, form=DLAPowerLaw()
    )
    for region in cont:
        region.params['scale'] = Scale(prior=prior.Fixed(1.0))
        region.params['beta'] = ContShape(prior=prior.Fixed(-1.0))
        region.params['log_NHI'] = ContShape(prior=prior.Fixed(21.0))
        region.params['b'] = ContShape(prior=prior.Fixed(50.0))
        region.params['redshift'] = ContShape(prior=prior.Fixed(0.0))
    spectra = Spectra([spec], redshift=z_sys)
    spectra.prepare(lc, cont)
    spectra.compute_scales(spectra.prepared_line_config, spectra.prepared_cont_config)
    _model_fn, args = model.ModelBuilder(
        spectra.prepared_line_config, spectra.prepared_cont_config, spectra
    ).build()
    return args


class TestREWUsesSystemicRedshift:
    """REW must evaluate the continuum with the model's ``z_sys``."""

    def test_emission_rew_matches_model_continuum(self, dla_emission_rew_setup):
        """Regression: ``_compute_rew_columns`` once evaluated forms at z_sys=0.

        The expected REW is built from ``form.evaluate`` called explicitly with
        ``z_sys``; the ``z_sys=0`` value is asserted to differ so the test would
        fail if the redshift were dropped again.
        """
        import jax.numpy as jnp

        from unite.continuum.compute import _resolve_region_params
        from unite.results import _compute_rew_columns

        args = dla_emission_rew_setup
        z_sys = args.redshift
        assert z_sys == 2.0

        ctx = {n: p.value for n, p in args.all_priors.items()}
        obs_low, obs_high, obs_center, cparams = _resolve_region_params(
            args, ctx, z_sys, 0
        )
        form = args.cont_forms[0]
        obs_wl = 1225.0 * (1.0 + z_sys)  # line sits at rest wavelength, z_line=0

        def cont_at(z):
            return float(
                form.evaluate(
                    jnp.asarray(obs_wl),
                    obs_center,
                    cparams,
                    obs_low,
                    obs_high,
                    0.0,
                    z,
                    args.canonical_unit,
                )
            )

        cont_correct, cont_wrong = cont_at(z_sys), cont_at(0.0)
        assert cont_correct > 0.0
        assert abs(cont_wrong / cont_correct - 1.0) > 0.1  # test is discriminating

        rew = _compute_rew_columns({}, args)['rew_LyaWing']
        flux_physical = args.line_flux_scales[0]
        expected = flux_physical / (
            cont_correct * args.continuum_scales[0] * (1 + z_sys)
        )
        np.testing.assert_allclose(rew, expected, rtol=1e-4)
