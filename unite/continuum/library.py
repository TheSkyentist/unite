"""Continuum functional forms: abstract base and concrete implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

import jax
import jax.numpy as jnp
import numpy as np
from astropy import constants as const, units as u
from astropy.units import Quantity
from jax import Array
from jax.scipy.special import wofz
from jax.typing import ArrayLike

from unite._utils import (
    C_KMS,
    _ensure_wavelength,
    _get_conversion_factor,
    _make_register,
    mm,
)
from unite.continuum.functions import (
    bernstein_eval,
    bspline_eval,
    chebval,
    planck_function,
)
from unite.prior import Fixed, Prior, Uniform

if TYPE_CHECKING:
    pass


def _gaussian_convolve_poly(coeffs: Array, lsf_fwhm: ArrayLike) -> Array:
    """Analytically convolve a polynomial with a Gaussian LSF.

    Given a polynomial ``p(x) = Σ c_i x^(n-i)`` (NumPy descending-order
    convention, degree *n* = ``len(coeffs) - 1``) and a Gaussian kernel with
    FWHM ``lsf_fwhm``, return the coefficients of the convolved polynomial
    ``(p * G)(x)``.

    A polynomial convolved with a Gaussian is still a polynomial of the same
    degree. Only even Gaussian moments contribute (odd moments vanish by
    symmetry), giving the coefficient update:

    .. code-block:: text

        c_j_new = sum_{k=0,2,4,...}^{N-j}  c_{j+k} * C(j+k, k) * (k-1)!! * sigma^k

    where ``(k-1)!!`` is the double factorial (the *k*-th even moment of
    a standard normal). See the
    :doc:`polynomial derivation </derivations/polynomial>` for a full derivation.

    For a monomial ``x^k`` convolved with ``N(0, s^2)``, the result is::

        sum_{j=0}^{floor(k/2)} C(k, 2j) * (2j-1)!! * s^{2j} * x^{k-2j}

    Parameters
    ----------
    coeffs : Array, shape ``(n+1,)``
        Polynomial coefficients in **descending** order
        (i.e. ``coeffs[0]`` is the leading coefficient for ``x^n``).
    lsf_fwhm : ArrayLike
        LSF FWHM in the same unit as *x*. Either scalar (shared by the whole
        polynomial) or pointwise (one value per evaluation point, e.g. from
        :meth:`ContinuumForm.evaluate`'s ``lsf_fwhm_pointwise`` contract), in
        which case the returned coefficients gain a matching trailing axis.

    Returns
    -------
    Array, shape ``(n+1,)`` or ``(n+1, *lsf_fwhm.shape)``
        Convolved polynomial coefficients, same descending-order convention.
    """
    lsf_fwhm = jnp.asarray(lsf_fwhm)
    sigma2 = (lsf_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))) ** 2
    n = coeffs.shape[0] - 1  # polynomial degree; static at trace time
    max_half = n // 2 + 1

    # Even Gaussian moments M[j] = (2j-1)!! * sigma^{2j}.
    # M[0] = 1; M[j] = M[j-1] * (2j-1) * sigma^2 for j >= 1.
    # Carry shape tracks sigma2's shape so this works for both scalar and
    # pointwise (per-evaluation-point) lsf_fwhm.
    if max_half > 1:

        def _moment_step(carry, j):
            cur = carry * (2 * j - 1) * sigma2
            return cur, cur

        init = jnp.ones_like(sigma2)
        _, rest = jax.lax.scan(_moment_step, init, jnp.arange(1, max_half))
        moments = jnp.concatenate([init[None], rest], axis=0)
    else:
        moments = jnp.ones((1, *sigma2.shape), dtype=sigma2.dtype)

    # Binomial coefficients C(k, 2j): pure NumPy — depends only on n (static).
    binom_np = np.zeros((n + 1, max_half))
    for k in range(n + 1):
        for j in range(min(k // 2, max_half - 1) + 1):
            val = 1.0
            for m in range(2 * j):
                val = val * (k - m) / (m + 1)
            binom_np[k, j] = val

    # Static scatter tensor: A[out_idx, i, j] = binom_np[n-i, j] when
    # out_idx == i + 2*j (and the entry is in range), else 0.
    # out[out_idx] = sum_i sum_j coeffs[i] * A[out_idx, i, j] * moments[j]
    #              = einsum('oij,j,i->o', A, moments, coeffs).
    a_np = np.zeros((n + 1, n + 1, max_half))
    for i in range(n + 1):
        k = n - i
        for j in range(min(k // 2, max_half - 1) + 1):
            a_np[i + 2 * j, i, j] = binom_np[k, j]

    return jnp.einsum(
        'oij,j...,i->o...',
        jnp.asarray(a_np),
        moments,
        coeffs,
        precision=jax.lax.Precision.HIGHEST,
    )


def _polyint_at(coeffs: Array, x: ArrayLike) -> Array:
    """Antiderivative of a polynomial evaluated at *x*.

    Given descending-order coefficients ``[a_n, ..., a_0]``, return the
    antiderivative ``P(x) = ∫ p(x') dx' = a_n/(n+1) * x^{n+1} + ... + a_0 * x``
    evaluated at each entry of *x* (constant of integration zero).

    Used by polynomial-based continuum forms to produce a cumulative-at-edges
    array: ``jnp.diff(P_at_edges) / jnp.diff(edges)`` recovers the exact
    pixel-averaged value of *p* over each pixel.

    Parameters
    ----------
    coeffs : Array, shape ``(n+1,)``
        Polynomial coefficients in descending order.
    x : ArrayLike
        Points at which to evaluate the antiderivative.

    Returns
    -------
    Array
        Antiderivative value at each *x*.
    """
    # Antiderivative coefficients (also descending), with zero constant term.
    n = coeffs.shape[0]
    divisors = jnp.arange(n, 0, -1, dtype=coeffs.dtype)
    anti = jnp.concatenate([coeffs / divisors, jnp.array([0.0], dtype=coeffs.dtype)])
    return jnp.polyval(anti, x)


def _polyint_convolved_per_interval(
    coeffs: Array, x: ArrayLike, lsf_fwhm_per_interval: ArrayLike
) -> Array:
    """Cumulative polynomial integral with one LSF per edge interval.

    Pixel ``i`` (between ``x[i]`` and ``x[i+1]``) is integrated exactly with the
    polynomial convolved by the Gaussian LSF *of that pixel*
    (``lsf_fwhm_per_interval[i]``).  The returned length-``E`` array is the
    running sum of those pixel integrals (starting at zero), so
    ``jnp.diff`` recovers them exactly and the caller's ``diff / widths`` gives
    the pixel average.  For a constant LSF the differences equal those of
    ``_polyint_at(_gaussian_convolve_poly(coeffs, lsf), x)``.

    Evaluating the LSF at the pixel (not at each edge) reproduces the
    output-position convention of the numerical convolution
    (``p * G_sigma(x)`` at ``x``) without the ``sigma * dsigma/dx`` term that a
    per-edge cumulative scheme would add.

    Parameters
    ----------
    coeffs : Array, shape ``(n+1,)``
        Polynomial coefficients in descending order.
    x : ArrayLike, shape ``(E,)``
        Edge positions (same unit and origin as the polynomial variable).
    lsf_fwhm_per_interval : ArrayLike, shape ``(E-1,)``
        LSF FWHM for each interval between consecutive edges, in the unit of *x*.

    Returns
    -------
    Array, shape ``(E,)``
    """
    x = jnp.asarray(x)
    conv = _gaussian_convolve_poly(coeffs, lsf_fwhm_per_interval)  # (n+1, E-1)
    n = coeffs.shape[0]
    divisors = jnp.arange(n, 0, -1, dtype=conv.dtype)[:, None]
    anti = jnp.concatenate([conv / divisors, jnp.zeros((1, conv.shape[1]))], axis=0)
    pv = jax.vmap(jnp.polyval, in_axes=(1, 0))
    pix = pv(anti, x[1:]) - pv(anti, x[:-1])
    return jnp.concatenate([jnp.zeros(1, dtype=pix.dtype), jnp.cumsum(pix)])


def _convolved_polyint(coeffs: Array, lsf_fwhm: ArrayLike, x: ArrayLike) -> Array:
    """Cumulative integral of a polynomial convolved with a Gaussian LSF.

    A scalar *lsf_fwhm* is one LSF for the whole region.  A 1-D *lsf_fwhm* of
    length ``len(x) - 1`` is one LSF per edge interval (pixel); see
    :func:`_polyint_convolved_per_interval`.  *lsf_fwhm* must be in the unit
    of *x* (the polynomial variable).
    """
    if jnp.ndim(lsf_fwhm) == 0:
        return _polyint_at(_gaussian_convolve_poly(coeffs, lsf_fwhm), x)
    return _polyint_convolved_per_interval(coeffs, x, lsf_fwhm)


def _cheb_to_mono_matrix(n: int) -> Array:
    """Build the (n x n) Chebyshev-to-monomial conversion matrix.

    Returns a matrix *M* such that ``M @ cheb_coeffs`` gives monomial
    coefficients in **ascending** order (``[a0, a1, ..., a_{n-1}]``).

    ``cheb_coeffs = [c0, c1, ..., c_{n-1}]`` represents
    ``c0*T0(x) + c1*T1(x) + ... + c_{n-1}*T_{n-1}(x)``.

    Built at Python time (not traced), so the matrix is a static constant.
    """
    import numpy as np
    from numpy.polynomial.chebyshev import cheb2poly

    M = np.zeros((n, n))  # noqa: N806
    for k in range(n):
        basis = np.zeros(n)
        basis[k] = 1.0
        # cheb2poly returns ascending monomial coefficients for T_k
        poly = cheb2poly(basis)
        M[: len(poly), k] = poly
    return jnp.array(M)


def _legendre_to_mono_matrix(n: int) -> Array:
    """Build the (n x n) Legendre-to-monomial conversion matrix.

    Returns a matrix *M* such that ``M @ leg_coeffs`` gives monomial
    coefficients in **ascending** order (``[a0, a1, ..., a_{n-1}]``).

    ``leg_coeffs = [a0, a1, ..., a_{n-1}]`` represents
    ``a0*P0(x) + a1*P1(x) + ... + a_{n-1}*P_{n-1}(x)``.

    Built at Python time (not traced), so the matrix is a static constant.
    """
    import numpy as np
    from numpy.polynomial.legendre import leg2poly

    M = np.zeros((n, n))  # noqa: N806
    for k in range(n):
        basis = np.zeros(n)
        basis[k] = 1.0
        # leg2poly returns ascending monomial coefficients for P_k
        poly = leg2poly(basis)
        M[: len(poly), k] = poly
    return jnp.array(M)


def _bernstein_to_mono_matrix(n: int) -> Array:
    """Build the ((n+1) x (n+1)) Bernstein-to-monomial conversion matrix.

    Returns a matrix *M* such that ``M @ bern_coeffs`` gives monomial
    coefficients in **ascending** order for the polynomial on ``[0, 1]``.

    ``bern_coeffs = [b0, b1, ..., b_n]`` represents
    ``Σ b_i * C(n,i) * t^i * (1-t)^{n-i}``.
    """
    import numpy as np
    from scipy.special import comb

    M = np.zeros((n + 1, n + 1))  # noqa: N806
    # Monomial coeff for t^k: Σ_{i=0}^{k} C(n,i) C(n-i, k-i) (-1)^{k-i} b_i
    for k in range(n + 1):
        for i in range(k + 1):
            M[k, i] = (
                comb(n, i, exact=True)
                * comb(n - i, k - i, exact=True)
                * (-1) ** (k - i)
            )
    return jnp.array(M)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_FORM_REGISTRY: dict[str, type[ContinuumForm]] = {}
_register = _make_register(_FORM_REGISTRY)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class ContinuumForm(ABC):
    """Abstract base class for continuum functional forms.

    Each subclass defines a parameterised continuum model that can be
    evaluated at an array of wavelengths.  Forms are stateless (or carry
    only static configuration like polynomial degree) and are fully
    serialisable for YAML round-trip.

    All forms share a unified parameter interface:

    * ``scale`` — the continuum flux at ``norm_wav``.
    * ``norm_wav`` — rest-frame reference wavelength where
      the continuum equals ``scale``.  Default prior is
      ``Fixed(region_center)``, pinning it to the region midpoint.  Pass an
      explicit :class:`~unite.continuum.config.ContinuumNormalizationWavelength`
      token with ``Fixed(value)`` to share a consistent reference wavelength
      across multiple regions.

    Subclasses must implement :meth:`param_names`, :meth:`default_priors`,
    :meth:`evaluate`, :meth:`to_dict`, and :meth:`from_dict`.
    """

    #: True if :meth:`integrate` accepts ``lsf_fwhm`` as a per-interval array
    #: (length ``len(edges) - 1``) instead of a scalar per region.
    supports_interval_lsf: bool = False

    @abstractmethod
    def param_names(self) -> tuple[str, ...]:
        """Names of the parameters this form requires.

        Returns
        -------
        tuple of str
            Parameter names.  Always includes ``'scale'`` and
            ``'norm_wav'``.
        """

    @abstractmethod
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        """Return sensible default priors for each parameter.

        The keys must match :meth:`param_names`.

        Parameters
        ----------
        region_center : float
            Midpoint of the continuum region, used as the default
            ``Fixed`` value for ``norm_wav``.

        Returns
        -------
        dict of str to Prior
        """

    @property
    def n_params(self) -> int:
        """Number of free parameters (including Fixed reference parameters)."""
        return len(self.param_names())

    @abstractmethod
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        """Evaluate the (optionally LSF-convolved) continuum model.

        All operations must use :mod:`jax.numpy` so the function is
        compatible with JAX tracing / JIT compilation.

        Parameters
        ----------
        wavelength : ArrayLike
            Wavelength array (observed frame).
        center : float
            Region midpoint in observed frame (passed for convenience;
            forms use ``params['norm_wav']`` instead).
        params : dict of str to ArrayLike
            Parameter values keyed by :meth:`param_names`.
            ``params['norm_wav']`` is already in observed
            frame (the model applies the systemic redshift before calling
            this method).
        obs_low : float
            Lower observed-frame wavelength bound of the region.
        obs_high : float
            Upper observed-frame wavelength bound of the region.
        lsf_fwhm : ArrayLike, optional
            LSF FWHM at each wavelength point (same unit as
            *wavelength*).  Default ``0.0`` means no LSF convolution.
        z_sys : float, optional
            Systemic redshift of the source.  Forms that evaluate in
            rest-frame (e.g. :class:`Template`) use this to convert
            observed-frame wavelengths to rest-frame.  Most forms ignore
            it.  Default ``0.0``.
        wl_unit : astropy.units.UnitBase, optional
            Unit of *wavelength*, *obs_low*, *obs_high* and
            ``params['norm_wav']``.  Forms that work internally in a fixed
            unit (e.g. microns or Angstroms) use it to convert, so the same
            form evaluates correctly whatever unit the caller works in.
            Required by forms that convert internally (the blackbodies and
            :class:`DLAPowerLaw`), which raise ``ValueError`` without it;
            ignored by the others.

        Returns
        -------
        Array
            Continuum flux at each wavelength.
        """

    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        """Cumulative continuum integral evaluated at edges.

        ``jnp.diff`` over the returned array (then divided by pixel widths)
        gives the pixel-averaged continuum.  The default implementation is
        a midpoint-rule cumulative sum via :meth:`evaluate`, which is exact
        for forms that vary linearly across a pixel (e.g. :class:`Linear`)
        and a reasonable approximation otherwise.  Polynomial-based forms
        override this method to use the exact antiderivative.

        Parameters
        ----------
        edges : ArrayLike, shape ``(E,)``
            Pixel edges (observed frame, canonical wavelength unit).
        center : float
            Region midpoint in observed frame.
        params : dict of str to ArrayLike
            Parameter values keyed by :meth:`param_names`.
        obs_low : float
            Lower observed-frame wavelength bound of the region.
        obs_high : float
            Upper observed-frame wavelength bound of the region.
        lsf_fwhm : ArrayLike, optional
            LSF FWHM scalar for the region; polynomial-based forms apply
            it via the analytic Gaussian-moment convolution.  Default
            ``0.0`` means no LSF convolution.
        z_sys : float, optional
            Systemic redshift; passed through to :meth:`evaluate`.
            Default ``0.0``.
        wl_unit : astropy.units.UnitBase, optional
            Unit of *edges*; passed through to :meth:`evaluate`.

        Returns
        -------
        Array, shape ``(E,)``
            Cumulative continuum integral at the edges.
        """
        edges_arr = jnp.asarray(edges)
        mids = 0.5 * (edges_arr[1:] + edges_arr[:-1])
        widths = jnp.diff(edges_arr)
        vals = self.evaluate(
            mids, center, params, obs_low, obs_high, lsf_fwhm, z_sys, wl_unit
        )
        return jnp.concatenate(
            [jnp.zeros(1, edges_arr.dtype), jnp.cumsum(vals * widths)]
        )

    @property
    def is_linear(self) -> bool:
        """Whether the form is linear in its fitted parameters.

        Linear forms can be solved exactly via weighted least squares.
        Nonlinear forms require iterative solvers (e.g. Gauss-Newton).

        Returns
        -------
        bool
        """
        return False

    def initial_guess(self) -> dict[str, float]:
        """Return starting values for the non-linear least-squares fit.

        Used by :func:`~unite.continuum.fit.fit_continuum_form` for forms with
        ``is_linear = False``.  Parameters not listed here start from the
        generic defaults (``scale`` at the median flux, ``temperature`` at
        5000, anything else at 0).  Override when 0 is a singular or
        unphysical starting point for a parameter.

        Returns
        -------
        dict of str to float
            Starting values keyed by parameter name.
        """
        return {}

    def linear_coeff_to_param(self, name: str, coeff: float) -> float:
        """Map a solved design-matrix coefficient to the reported parameter value.

        Identity by default. Override when a parameter enters through a
        nonlinear reparametrization of the true linear quantity (e.g.
        :class:`Linear`'s ``angle``, linear in ``tan(angle)`` not ``angle``).

        Parameters
        ----------
        name : str
            Parameter name (one of :meth:`param_names`).
        coeff : float
            Solved coefficient for that parameter's design column.

        Returns
        -------
        float
            The value to report as ``params[name]``.
        """
        return coeff

    @abstractmethod
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        """Physical unit mapping for each parameter.

        Parameters
        ----------
        flux_unit : astropy.units.UnitBase
            Flux density unit of the spectrum (e.g. ``u.Unit('erg s-1 cm-2 AA-1')``).
        wl_unit : astropy.units.UnitBase
            Canonical wavelength unit (e.g. ``u.um``).

        Returns
        -------
        dict of str to (bool, unit)
            For each parameter name: ``(apply_continuum_scale, physical_unit)``.
            If ``apply_continuum_scale`` is ``True``, multiply the sampled value
            by ``continuum_scale`` to recover the physical quantity.
            ``physical_unit`` is the resulting astropy unit, or ``None`` for
            dimensionless parameters.
        """

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialize to a YAML-safe dictionary."""

    @classmethod
    @abstractmethod
    def from_dict(cls, d: dict) -> ContinuumForm:
        """Deserialize from a dictionary."""

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return True

    def __hash__(self) -> int:
        return hash(type(self).__name__)

    def _unit_factor(self, to: u.UnitBase, wl_unit: u.UnitBase | None) -> float:
        """Return the factor converting wavelengths in ``wl_unit`` to ``to``.

        ``wl_unit`` is a static (non-traced) astropy unit, so the result is a
        Python float that JAX folds into the compiled graph as a constant.

        Raises
        ------
        ValueError
            If ``wl_unit`` is ``None``.  Forms that convert internally cannot
            guess the caller's unit, and guessing (e.g. from the unit the region
            was written in) is what caused GH issue 30.
        """
        if wl_unit is None:
            msg = (
                f'{type(self).__name__} converts wavelengths internally and needs '
                'the unit of the wavelengths passed to evaluate()/integrate(); '
                'pass wl_unit=<astropy unit>.'
            )
            raise ValueError(msg)
        return _get_conversion_factor(wl_unit, to)

    def _rest_frame_um(
        self,
        wavelength: ArrayLike,
        norm_wav: ArrayLike,
        z_sys: float,
        wl_unit: u.UnitBase | None,
    ) -> tuple[Array, Array]:
        """Return ``(wavelength, norm_wav)`` as rest-frame microns.

        ``wavelength`` and ``norm_wav`` are observed-frame values in ``wl_unit``
        (the model applies ``1 + z_sys`` to the rest-frame ``norm_wav``
        parameter before calling the form).  Forms with a physical
        interpretation (temperature, dust optical depth) evaluate on these so
        their parameters do not depend on the source redshift.
        """
        factor = self._unit_factor(u.um, wl_unit) / (1.0 + z_sys)
        return jnp.asarray(wavelength) * factor, jnp.asarray(norm_wav) * factor

    def _prepare(self, low: u.Quantity, high: u.Quantity) -> None:
        """Adapt the form to the specific continuum region.

        Used for ensuring units and ranges are consistent with the region bounds.

        Parameters
        ----------
        low : astropy.units.Quantity
            Lower bound of the continuum region in the region's wavelength unit.
        high : astropy.units.Quantity
            Upper bound of the continuum region in the region's wavelength unit.
        """
        return None

    def __repr__(self) -> str:
        return f'{type(self).__name__}()'


# ---------------------------------------------------------------------------
# Deserialization helper
# ---------------------------------------------------------------------------


def form_from_dict(d: dict) -> ContinuumForm:
    """Reconstruct a :class:`ContinuumForm` from a serialised dictionary.

    Parameters
    ----------
    d : dict
        Must contain a ``'type'`` key matching a registered form name.

    Returns
    -------
    ContinuumForm

    Raises
    ------
    ValueError
        If the type is not recognised.
    """
    type_name = d['type']
    if type_name not in _FORM_REGISTRY:
        msg = f'Unknown ContinuumForm type: {type_name!r}'
        raise ValueError(msg)
    return _FORM_REGISTRY[type_name].from_dict(d)


def get_form(name_or_form: str | ContinuumForm, **kwargs) -> ContinuumForm:
    r"""Get a :class:`ContinuumForm` by name or pass through an existing instance.

    Parameters
    ----------
    name_or_form : str or ContinuumForm
        A registered form name (e.g. ``'Linear'``, ``'PowerLaw'``,
        ``'Polynomial'``) or an existing :class:`ContinuumForm` instance.
    \*\*kwargs
        Passed to the form constructor when *name_or_form* is a string
        (e.g. ``get_form('Polynomial', degree=3)``).

    Returns
    -------
    ContinuumForm

    Raises
    ------
    ValueError
        If the name is not recognised.

    Examples
    --------
    >>> get_form('Linear')
    Linear()
    >>> get_form('Polynomial', degree=3)
    Polynomial(degree=3)
    >>> get_form(Linear())  # pass-through
    Linear()
    """
    if isinstance(name_or_form, ContinuumForm):
        return name_or_form
    if name_or_form not in _FORM_REGISTRY:
        msg = f'Unknown ContinuumForm type: {name_or_form!r}. Available: {sorted(_FORM_REGISTRY)}'
        raise ValueError(msg)
    return _FORM_REGISTRY[name_or_form](**kwargs)


# ---------------------------------------------------------------------------
# Piecewise / region-local forms
# ---------------------------------------------------------------------------


@_register
class Linear(ContinuumForm):
    """Linear continuum: ``scale + slope * (wavelength - norm_wav)``.

    This form has no constructor parameters.

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``slope`` — Continuum slope in flux per wavelength unit.
      Default prior: ``Uniform(-10, 10)``.
    * ``norm_wav`` — Reference wavelength where the
      continuum equals ``scale``.
      Default prior: ``Fixed(region_center)``.
    """

    @property
    @override
    def is_linear(self) -> bool:
        return True

    @override
    def linear_coeff_to_param(self, name: str, coeff: float) -> float:
        if name == 'angle':
            # design column is tan(1) * dwav, so coeff * tan(1) = tan(angle)
            return float(jnp.arctan(coeff * jnp.tan(1.0)))
        return coeff

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'angle', 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'angle': Uniform(-np.pi / 2, np.pi / 2),
            'norm_wav': Fixed(region_center),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'angle': (False, None),
            'norm_wav': (False, wl_unit),
        }

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        nw = params['norm_wav']
        return params['scale'] + jnp.tan(params['angle']) * (wavelength - nw)

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # Linear is preserved exactly under Gaussian convolution, so LSF is a
        # no-op.  The antiderivative of ``scale + slope * (λ - nw)`` is
        # ``scale * (λ - nw) + slope * (λ - nw)² / 2`` (constant of integration
        # zero); ``jnp.diff`` then recovers the exact pixel integral.
        nw = params['norm_wav']
        x = jnp.asarray(edges) - nw
        slope = jnp.tan(params['angle'])
        return jnp.asarray(params['scale']) * x + 0.5 * slope * x * x

    @override
    def to_dict(self) -> dict:
        return {'type': 'Linear'}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Linear:
        return cls()


@_register
class Polynomial(ContinuumForm):
    """Polynomial continuum of configurable degree.

    Evaluates ``scale + c1*x + c2*x**2 + ...`` where
    ``x = wavelength - norm_wav``.

    Parameters
    ----------
    degree : int
        Polynomial degree (default 1).

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``c1, c2, ...`` — Higher-order polynomial coefficients.
      Default prior: ``Uniform(-10, 10)`` each.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.

    """

    supports_interval_lsf = True

    def __init__(self, degree: int = 1) -> None:
        if degree < 0:
            msg = f'Polynomial degree must be >= 0, got {degree}'
            raise ValueError(msg)
        self._degree = degree

    @property
    @override
    def is_linear(self) -> bool:
        return True

    @property
    def degree(self) -> int:
        """Polynomial degree."""
        return self._degree

    @override
    def param_names(self) -> tuple[str, ...]:
        if self._degree == 0:
            return ('scale', 'norm_wav')
        return ('scale', *(f'c{i}' for i in range(1, self._degree + 1)), 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {'scale': Uniform(0, 2)}
        for i in range(1, self._degree + 1):
            priors[f'c{i}'] = Uniform(-10, 10)
        priors['norm_wav'] = Fixed(region_center)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        d: dict[str, tuple[bool, u.UnitBase | None]] = {'scale': (True, flux_unit)}
        for i in range(1, self._degree + 1):
            d[f'c{i}'] = (True, flux_unit / wl_unit**i)
        d['norm_wav'] = (False, wl_unit)
        return d

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        nw = params['norm_wav']
        x = wavelength - nw
        # Monomial coefficients in descending order: c_n, ..., c_1, scale.
        mono = jnp.array(
            [params[f'c{i}'] for i in range(self._degree, 0, -1)] + [params['scale']]
        )
        convolved = _gaussian_convolve_poly(mono, lsf_fwhm)
        return jnp.polyval(convolved, x)

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        nw = params['norm_wav']
        x = jnp.asarray(edges) - nw
        mono = jnp.array(
            [params[f'c{i}'] for i in range(self._degree, 0, -1)] + [params['scale']]
        )
        return _convolved_polyint(mono, lsf_fwhm, x)

    @override
    def to_dict(self) -> dict:
        return {'type': 'Polynomial', 'degree': self._degree}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Polynomial:
        return cls(degree=d['degree'])

    @override
    def __repr__(self) -> str:
        return f'Polynomial(degree={self._degree})'


def _normalize_wavelength(
    wavelength: ArrayLike,
    center: float,
    obs_low: float,
    obs_high: float,
    stretch: float,
) -> tuple[Array, float]:
    """Map observed wavelengths to the normalised coordinate used by Chebyshev/Bernstein.

    Both forms normalize ``wavelength`` to the interval ``[-1, 1]`` (for
    Chebyshev) or ``[0, 1]`` (for Bernstein) using the same scale factor
    ``(obs_high - obs_low) / 2 * stretch``.  This helper computes the
    shared scale factor and the intermediate ``u = (w - center) / scale``
    coordinate; callers apply the form-specific final transformation.

    Returns ``(u, scale_factor)`` where ``u = (wavelength - center) / scale_factor``.
    """
    scale_factor = (obs_high - obs_low) / 2 * stretch
    u = (jnp.asarray(wavelength) - center) / scale_factor
    return u, scale_factor


@_register
class Chebyshev(ContinuumForm):
    """Chebyshev polynomial continuum of configurable order.

    Evaluates a Chebyshev series on coordinates normalized to ``[-1, 1]``
    within the continuum region, normalized so that the continuum equals
    ``scale`` at ``norm_wav``.  Numerically more stable than a standard
    polynomial basis for higher orders.

    The x-coordinate is ``(wavelength - center) / (half_width * stretch)``
    where ``half_width`` is derived from the region bounds passed to
    :meth:`evaluate`, and ``stretch`` is a form-specific scaling factor
    (default ``1.0`` for identity normalization).

    The continuum is parameterized as ``scale * T(x) / T(x_nw)`` where
    ``T`` is the Chebyshev series with constant term fixed at 1.0,
    and ``x_nw`` is the normalized coordinate at ``norm_wav``.

    Parameters
    ----------
    order : int
        Chebyshev order (default 2).  Number of coefficients = order + 1.
    stretch : float
        Stretch factor to scale the region normalization (default 1.0).

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``c1, c2, ...`` — Higher-order Chebyshev coefficients (normalized to constant term 1.0).
      Default prior: ``Uniform(-10, 10)`` each.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.

    """

    supports_interval_lsf = True

    def __init__(self, order: int = 2, stretch: float = 1.0) -> None:
        if order < 0:
            msg = f'Chebyshev order must be >= 0, got {order}'
            raise ValueError(msg)
        self._order = order
        if stretch <= 0:
            msg = f'Chebyshev stretch factor must be > 0, got {stretch}'
            raise ValueError(msg)
        self._stretch = stretch
        # Static Chebyshev-to-monomial conversion matrix.
        self._cheb2mono = _cheb_to_mono_matrix(order + 1)

    @property
    @override
    def is_linear(self) -> bool:
        return False

    @property
    def order(self) -> int:
        """Chebyshev order."""
        return self._order

    @property
    def stretch(self) -> float:
        """Stretch factor for the region normalization."""
        return self._stretch

    @override
    def param_names(self) -> tuple[str, ...]:
        if self._order == 0:
            return ('scale', 'norm_wav')
        return ('scale', *(f'c{i}' for i in range(1, self._order + 1)), 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {'scale': Uniform(0, 2)}
        for i in range(1, self._order + 1):
            priors[f'c{i}'] = Uniform(-10, 10)
        priors['norm_wav'] = Fixed(region_center)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        # Only ``scale`` carries flux units.  The coefficients are dimensionless
        # shape ratios (first coefficient fixed at 1; the function is
        # ``scale * shape / shape_nw``), so they are not scaled by the continuum.
        d: dict[str, tuple[bool, u.UnitBase | None]] = {'scale': (True, flux_unit)}
        for i in range(1, self._order + 1):
            d[f'c{i}'] = (False, None)
        d['norm_wav'] = (False, wl_unit)
        return d

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        x, scale_factor = _normalize_wavelength(
            wavelength, center, obs_low, obs_high, self._stretch
        )
        x_nw, _ = _normalize_wavelength(
            params['norm_wav'], center, obs_low, obs_high, self._stretch
        )
        cheb_coeffs = jnp.array(
            [1.0] + [params[f'c{i}'] for i in range(1, self._order + 1)]
        )
        mono = mm(self._cheb2mono, cheb_coeffs)[::-1]  # ascending → descending
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / scale_factor
        convolved = _gaussian_convolve_poly(mono, lsf_fwhm_scaled)
        shape = jnp.polyval(convolved, x)
        shape_nw = chebval(x_nw, cheb_coeffs)
        return params['scale'] * shape / shape_nw

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        x, scale_factor = _normalize_wavelength(
            edges, center, obs_low, obs_high, self._stretch
        )
        x_nw, _ = _normalize_wavelength(
            params['norm_wav'], center, obs_low, obs_high, self._stretch
        )
        cheb_coeffs = jnp.array(
            [1.0] + [params[f'c{i}'] for i in range(1, self._order + 1)]
        )
        mono = mm(self._cheb2mono, cheb_coeffs)[::-1]
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / scale_factor
        # Antiderivative in normalised coord; rescale to λ by dλ/du = scale_factor.
        shape_anti = _convolved_polyint(mono, lsf_fwhm_scaled, x) * scale_factor
        shape_nw = chebval(x_nw, cheb_coeffs)
        return params['scale'] * shape_anti / shape_nw

    @override
    def to_dict(self) -> dict:
        return {'type': 'Chebyshev', 'order': self._order, 'stretch': self._stretch}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Chebyshev:
        return cls(order=d['order'], stretch=d.get('stretch', 1.0))

    @override
    def __repr__(self) -> str:
        return f'Chebyshev(order={self._order}, stretch={self._stretch})'


@_register
class Legendre(ContinuumForm):
    """Legendre polynomial continuum of configurable order.

    Evaluates a Legendre series on coordinates normalized to ``[-1, 1]``
    within the continuum region.  Unlike :class:`Chebyshev` and
    :class:`Polynomial`, there is no ``norm_wav`` parameter: ``scale`` is
    the **mean continuum level** over the region (the coefficient of
    ``P_0``).  The higher-order terms ``P_1, P_2, ...`` each integrate to
    zero over ``[-1, 1]``, so ``p1, p2, ...`` are pure shape parameters
    with no net contribution to the mean flux.

    This differs from all other polynomial continuum forms where ``scale``
    is the value at a reference wavelength.  Here ``scale`` is the
    integral-averaged flux density over the region.

    The x-coordinate is ``(wavelength - center) / ((obs_high - obs_low) / 2)``,
    mapping the region bounds exactly to ``[-1, 1]``.

    Parameters
    ----------
    order : int
        Legendre order (default 2).  Number of free parameters = order + 1
        (``scale`` plus ``p1`` through ``p{order}``).

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Mean continuum flux density over the region (coefficient
      of ``P_0``).  Default prior: ``Uniform(0, 2)``.  Set to
      ``Uniform(-2, 2)`` for regions with calibration artefacts that may
      drive the continuum negative.
    * ``p1, p2, ...`` — Higher-order Legendre coefficients, same flux units
      as ``scale``.  Each integrates to zero over the region.
      Default prior: ``Uniform(-10, 10)`` each.

    """

    supports_interval_lsf = True

    def __init__(self, order: int = 2) -> None:
        if order < 0:
            msg = f'Legendre order must be >= 0, got {order}'
            raise ValueError(msg)
        self._order = order
        self._leg2mono = _legendre_to_mono_matrix(order + 1)

    @property
    @override
    def is_linear(self) -> bool:
        return False

    @property
    def order(self) -> int:
        """Legendre order."""
        return self._order

    @override
    def param_names(self) -> tuple[str, ...]:
        if self._order == 0:
            return ('scale',)
        return ('scale', *(f'p{i}' for i in range(1, self._order + 1)))

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {'scale': Uniform(0, 2)}
        for i in range(1, self._order + 1):
            priors[f'p{i}'] = Uniform(-10, 10)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        # Legendre coordinates are dimensionless, so all coefficients share flux_unit.
        d: dict[str, tuple[bool, u.UnitBase | None]] = {'scale': (True, flux_unit)}
        for i in range(1, self._order + 1):
            d[f'p{i}'] = (True, flux_unit)
        return d

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        x, scale_factor = _normalize_wavelength(
            wavelength, center, obs_low, obs_high, 1.0
        )
        leg_coeffs = jnp.array(
            [params['scale']] + [params[f'p{i}'] for i in range(1, self._order + 1)]
        )
        mono = mm(self._leg2mono, leg_coeffs)[::-1]  # ascending → descending
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / scale_factor
        convolved = _gaussian_convolve_poly(mono, lsf_fwhm_scaled)
        return jnp.polyval(convolved, x)

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        x, scale_factor = _normalize_wavelength(edges, center, obs_low, obs_high, 1.0)
        leg_coeffs = jnp.array(
            [params['scale']] + [params[f'p{i}'] for i in range(1, self._order + 1)]
        )
        mono = mm(self._leg2mono, leg_coeffs)[::-1]  # ascending → descending
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / scale_factor
        # Antiderivative in normalised coord; rescale to λ by dλ/du = scale_factor.
        return _convolved_polyint(mono, lsf_fwhm_scaled, x) * scale_factor

    @override
    def to_dict(self) -> dict:
        return {'type': 'Legendre', 'order': self._order}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Legendre:
        return cls(order=d['order'])

    @override
    def __repr__(self) -> str:
        return f'Legendre(order={self._order})'


@_register
class BSpline(ContinuumForm):
    """B-spline continuum with local knot control.

    The knot vector must be set via *knots* at construction time (typically
    derived from the wavelength coverage of the spectrum).  Knots should be
    in the same wavelength unit as the :class:`ContinuumRegion` bounds;
    they are converted to the canonical unit at region construction time via
    :meth:`_prepare`. Knots must fall within the region bounds.

    The continuum is normalized so that it equals ``scale`` at ``norm_wav``,
    parameterized as ``scale * S(u) / S(u_nw)`` where ``S`` is the B-spline
    series with first coefficient fixed at 1.0, and ``u_nw`` is the normalized
    coordinate at ``norm_wav``.

    Parameters
    ----------
    knots : u.Quantity
        Knot vector in wavelength units. It is automatically clamped at the region bounds.
    degree : int
        Spline degree (default 3 for cubic).

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``coeff_1, coeff_2, …`` — Remaining B-spline coefficients (normalized to first 1.0).
      Default prior: ``Uniform(-10, 10)`` each.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.

    """

    def __init__(self, knots: u.Quantity, degree: int = 3) -> None:
        if isinstance(knots, u.Quantity):
            self._knots: u.Quantity = _ensure_wavelength(knots, 'knots', ndim=1)
        else:
            raise ValueError(
                f'knots must be an astropy Quantity with length units, got {knots}'
            )
        self._degree = degree
        self._n_basis = len(self._knots) + degree + 1

    @property
    @override
    def is_linear(self) -> bool:
        return False

    @property
    def degree(self) -> int:
        """Spline degree."""
        return self._degree

    @property
    def n_basis(self) -> int:
        """Number of B-spline basis functions."""
        return self._n_basis

    @property
    def knots(self) -> u.Quantity:
        """Knot vector (in the original units passed at construction)."""
        return self._knots

    @override
    def param_names(self) -> tuple[str, ...]:
        if self._n_basis == 1:
            return ('scale', 'norm_wav')
        return ('scale', *(f'coeff_{i}' for i in range(1, self._n_basis)), 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {'scale': Uniform(0, 2)}
        for i in range(1, self._n_basis):
            priors[f'coeff_{i}'] = Uniform(-10, 10)
        priors['norm_wav'] = Fixed(region_center)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        # Only ``scale`` carries flux units.  The coefficients are dimensionless
        # shape ratios: the function is ``scale * S(u) / S(u_nw)`` with the
        # first coefficient fixed at 1, so they must not be multiplied by
        # the continuum scale.
        d: dict[str, tuple[bool, u.UnitBase | None]] = {'scale': (True, flux_unit)}
        for i in range(1, self._n_basis):
            d[f'coeff_{i}'] = (False, None)
        d['norm_wav'] = (False, wl_unit)
        return d

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for BSpline (non-polynomial basis).
        # Normalize wavelengths relative to the knot range
        obs_range = obs_high - obs_low

        # Map wavelengths to the same coordinate system as the knots
        u = 2 * (wavelength - obs_low) / obs_range - 1

        # Map norm_wav to the same coordinate system
        nw = params['norm_wav']
        u_nw = 2 * (nw - obs_low) / obs_range - 1

        # Knots were normalised to [-1, 1] in the rest-frame region in _prepare;
        # this is frame-independent, so it is valid for any z_sys.
        knots_norm = self._knots_eval

        shape_coeffs = jnp.concatenate(
            [jnp.array([1.0])]
            + [jnp.atleast_1d(params[f'coeff_{i}']) for i in range(1, self._n_basis)]
        )
        shape = bspline_eval(u, shape_coeffs, knots_norm, self._degree)
        _snw = bspline_eval(
            jnp.atleast_1d(u_nw), shape_coeffs, knots_norm, self._degree
        )
        shape_nw = _snw[0]
        return params['scale'] * shape / shape_nw

    @override
    def _prepare(self, low: u.Quantity, high: u.Quantity) -> None:
        """Validate and prepare the knot vector for evaluation within the region bounds."""
        if any((self._knots <= low) | (self._knots >= high)):
            msg = f'All knots must be within the region bounds [{low}, {high}], got {self._knots}'
            raise ValueError(msg)
        # Add n-1 extra knots at each end for clamping (B-spline convention)
        p = self._degree + 1
        knots_clamped = jnp.concatenate(
            [
                low.value * jnp.ones(p),
                self._knots.to(low.unit).value,
                high.value * jnp.ones(p),
            ]
        )
        # Normalise to [-1, 1] over the region (frame-independent).
        self._knots_eval = (
            2 * (knots_clamped - low.value) / (high.value - low.value) - 1
        )

    @override
    def to_dict(self) -> dict:
        return {
            'type': 'BSpline',
            'knots': self._knots.value.tolist(),
            'unit': str(self._knots.unit),
            'degree': self._degree,
        }

    @classmethod
    @override
    def from_dict(cls, d: dict) -> BSpline:
        return cls(knots=d['knots'] * u.Unit(d['unit']), degree=d.get('degree', 3))

    @override
    def __repr__(self) -> str:
        return f'BSpline(degree={self._degree}, knots={self._knots})'


@_register
class Bernstein(ContinuumForm):
    """Global Bernstein polynomial continuum, normalized at a reference wavelength.

    Evaluates a Bernstein series on coordinates normalized to ``[0, 1]``
    within the continuum region, normalized so that the continuum equals
    ``scale`` at ``norm_wav``.

    The wavelength range is derived from the region bounds passed to
    :meth:`evaluate`, normalized to ``[0, 1]`` for the Bernstein basis.
    The ``stretch`` parameter optionally scales the region normalization.

    The continuum is parameterized as ``scale * B(t) / B(t_nw)`` where
    ``B`` is the Bernstein series with first term fixed at 1.0, and ``t_nw``
    is the normalized coordinate at ``norm_wav``.

    Parameters
    ----------
    degree : int
        Polynomial degree (default 4).  Number of coefficients = degree + 1.
    stretch : float
        Stretch factor to scale the region normalization (default 1.0).

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``coeff_1, coeff_2, …`` — Remaining Bernstein coefficients (normalized to first term 1.0).
      Default prior: ``Uniform(-10, 10)`` each.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.

    """

    supports_interval_lsf = True

    def __init__(self, degree: int = 4, stretch: float = 1.0) -> None:
        from scipy.special import comb

        self._degree = degree
        if stretch <= 0:
            msg = f'Bernstein stretch factor must be > 0, got {stretch}'
            raise ValueError(msg)
        self._stretch = stretch
        self._binom = jnp.array(
            [comb(degree, i, exact=True) for i in range(degree + 1)], dtype=float
        )
        # Static Bernstein-to-monomial conversion matrix.
        self._bern2mono = _bernstein_to_mono_matrix(degree)

    @property
    @override
    def is_linear(self) -> bool:
        return False

    @property
    def degree(self) -> int:
        """Polynomial degree."""
        return self._degree

    @property
    def stretch(self) -> float:
        """Stretch factor for the region normalization."""
        return self._stretch

    @override
    def param_names(self) -> tuple[str, ...]:
        if self._degree == 0:
            return ('scale', 'norm_wav')
        return (
            'scale',
            *(f'coeff_{i}' for i in range(1, self._degree + 1)),
            'norm_wav',
        )

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {'scale': Uniform(0, 2)}
        for i in range(1, self._degree + 1):
            priors[f'coeff_{i}'] = Uniform(0, 10)
        priors['norm_wav'] = Fixed(region_center)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        # Only ``scale`` carries flux units.  The coefficients are dimensionless
        # shape ratios (first coefficient fixed at 1; the function is
        # ``scale * shape / shape_nw``), so they are not scaled by the continuum.
        d: dict[str, tuple[bool, u.UnitBase | None]] = {'scale': (True, flux_unit)}
        for i in range(1, self._degree + 1):
            d[f'coeff_{i}'] = (False, None)
        d['norm_wav'] = (False, wl_unit)
        return d

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # u ∈ [-1, 1]; t = (u + 1) / 2 ∈ [0, 1] for Bernstein basis.
        u, scale_factor = _normalize_wavelength(
            wavelength, center, obs_low, obs_high, self._stretch
        )
        u_nw, _ = _normalize_wavelength(
            params['norm_wav'], center, obs_low, obs_high, self._stretch
        )
        t = (u + 1) / 2
        t_nw = (u_nw + 1) / 2
        coeffs = jnp.concatenate(
            [jnp.array([1.0])]
            + [jnp.atleast_1d(params[f'coeff_{i}']) for i in range(1, self._degree + 1)]
        )
        mono = mm(self._bern2mono, coeffs)[::-1]  # ascending → descending
        # LSF FWHM in t-coordinate: dt/dλ = 1 / (2 * scale_factor)
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / (2.0 * scale_factor)
        convolved = _gaussian_convolve_poly(mono, lsf_fwhm_scaled)
        shape = jnp.polyval(convolved, t)
        shape_nw = bernstein_eval(jnp.atleast_1d(t_nw), coeffs, self._binom)
        return cast(Array, params['scale'] * shape / shape_nw)

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        u, scale_factor = _normalize_wavelength(
            edges, center, obs_low, obs_high, self._stretch
        )
        u_nw, _ = _normalize_wavelength(
            params['norm_wav'], center, obs_low, obs_high, self._stretch
        )
        t = (u + 1) / 2
        t_nw = (u_nw + 1) / 2
        coeffs = jnp.concatenate(
            [jnp.array([1.0])]
            + [jnp.atleast_1d(params[f'coeff_{i}']) for i in range(1, self._degree + 1)]
        )
        mono = mm(self._bern2mono, coeffs)[::-1]
        lsf_fwhm_scaled = jnp.asarray(lsf_fwhm) / (2.0 * scale_factor)
        # Antiderivative in t-coord; rescale to λ via dλ/dt = 2 * scale_factor.
        shape_anti = _convolved_polyint(mono, lsf_fwhm_scaled, t) * (2.0 * scale_factor)
        shape_nw = bernstein_eval(jnp.atleast_1d(t_nw), coeffs, self._binom)
        return params['scale'] * shape_anti / shape_nw

    @override
    def to_dict(self) -> dict:
        return {'type': 'Bernstein', 'degree': self._degree, 'stretch': self._stretch}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Bernstein:
        return cls(degree=d['degree'], stretch=d.get('stretch', 1.0))

    @override
    def __repr__(self) -> str:
        return f'Bernstein(degree={self._degree}, stretch={self._stretch})'


@_register
class PowerLaw(ContinuumForm):
    """Power-law continuum: ``scale * (wavelength / norm_wav) ** beta``.

    This form has no constructor parameters.

    To share a consistent reference wavelength across multiple regions
    (required for physically meaningful parameter sharing), pass a
    :class:`~unite.continuum.config.ContinuumNormalizationWavelength` with
    ``Fixed(value)`` carrying your chosen reference wavelength.

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum level at ``norm_wav``.
      Default prior: ``Uniform(0, 10)``.
    * ``beta`` — Power-law index (dimensionless).
      Default prior: ``Uniform(-5, 5)``.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.
    """

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'beta', 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'beta': Uniform(-5, 5),
            'norm_wav': Fixed(region_center),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'beta': (False, None),
            'norm_wav': (False, wl_unit),
        }

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for PowerLaw.
        nw = params['norm_wav']
        return cast(Array, params['scale'] * (wavelength / nw) ** params['beta'])

    @override
    def integrate(
        self,
        edges: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for PowerLaw (same as evaluate).
        # Returns cumulative antiderivative at edges; diff/widths gives pixel averages.
        edges_arr = jnp.asarray(edges)
        nw = params['norm_wav']
        beta = params['beta']
        bp1 = beta + 1.0
        # Power-rule antiderivative of (w/nw)^beta = w^bp1 / (bp1 * nw^beta).
        anti_power = edges_arr**bp1 / (bp1 * nw**beta)
        # beta = -1 fallback: antiderivative of 1/w is nw * ln(w).
        anti_log = nw * jnp.log(edges_arr)
        anti = jnp.where(jnp.abs(bp1) > 1e-10, anti_power, anti_log)
        return cast(Array, params['scale'] * (anti - anti[0]))

    @override
    def to_dict(self) -> dict:
        return {'type': 'PowerLaw'}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> PowerLaw:
        return cls()


@_register
class Blackbody(ContinuumForm):
    """Planck blackbody continuum normalized at a reference wavelength.

    Evaluates ``scale * B_λ(T) / B_λ(norm_wav, T)`` so that
    *scale* directly represents the continuum flux at
    ``norm_wav``.  Wavelength parameters may be in any unit;
    automatic unit conversion to microns is applied internally.

    ``norm_wav`` is a named parameter with a default
    ``Fixed(region_center)`` prior.  Pass an explicit
    :class:`~unite.continuum.config.ContinuumNormalizationWavelength` with
    ``Fixed(value)`` to pin it to a specific wavelength across multiple
    regions — essential for physically consistent normalization when fitting
    a single blackbody across disjoint spectral windows.

    **Rest-frame parametrization.**  The Planck function is evaluated at
    ``λ_obs / (1 + z_sys)``, so ``temperature`` is the *rest-frame* temperature
    and does not depend on the source redshift (an observed-frame fit would
    return ``T / (1 + z)``).  ``scale`` remains the *observed* flux density at
    ``norm_wav``.

    This form has no constructor parameters.

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum flux at ``norm_wav``
      (in units of ``continuum_scale``).
      Default prior: ``Uniform(0, 10)``.
    * ``temperature`` — Rest-frame blackbody temperature in Kelvin.
      Default prior: ``Uniform(100, 50000)``.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.
    """

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'temperature', 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'temperature': Uniform(100, 50000),
            'norm_wav': Fixed(region_center),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'temperature': (False, u.K),
            'norm_wav': (False, wl_unit),
        }

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for Blackbody.
        wl_um, nw_um = self._rest_frame_um(
            wavelength, params['norm_wav'], z_sys, wl_unit
        )
        bb = planck_function(wl_um, params['temperature'], nw_um)
        return params['scale'] * bb

    @override
    def to_dict(self) -> dict:
        return {'type': 'Blackbody'}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Blackbody:
        return cls()


@_register
class ModifiedBlackbody(ContinuumForm):
    """Modified blackbody: ``scale * B_λ(T) * (λ / norm_wav)^beta / B_λ(nw, T)``.

    The power-law modifier *beta* broadens (beta > 0) or narrows (beta < 0)
    the SED relative to a pure blackbody.  *beta = 0* recovers
    :class:`Blackbody`.  Wavelength parameters may be in any unit;
    automatic unit conversion to microns is applied internally.

    ``norm_wav`` is a named parameter with a default
    ``Fixed(region_center)`` prior.  Share a
    :class:`~unite.continuum.config.ContinuumNormalizationWavelength` token
    across regions to enforce a consistent reference wavelength.

    **Rest-frame parametrization.**  The Planck function is evaluated at
    ``λ_obs / (1 + z_sys)``, so ``temperature`` is the *rest-frame* temperature
    and does not depend on the source redshift (an observed-frame fit would
    return ``T / (1 + z)``).  ``scale`` remains the *observed* flux density at
    ``norm_wav``.

    This form has no constructor parameters.

    Notes
    -----
    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Continuum flux at ``norm_wav``
      (in units of ``continuum_scale``).
      Default prior: ``Uniform(0, 10)``.
    * ``temperature`` — Rest-frame blackbody temperature in Kelvin.
      Default prior: ``Uniform(100, 50000)``.
    * ``beta`` — Power-law modifier index (dimensionless).
      Default prior: ``Uniform(-4, 4)``.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.
    """

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'temperature', 'beta', 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'temperature': Uniform(100, 50000),
            'beta': Uniform(-4, 4),
            'norm_wav': Fixed(region_center),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'temperature': (False, u.K),
            'beta': (False, None),
            'norm_wav': (False, wl_unit),
        }

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for ModifiedBlackbody.
        wl_um, nw_um = self._rest_frame_um(
            wavelength, params['norm_wav'], z_sys, wl_unit
        )
        bb = planck_function(wl_um, params['temperature'], nw_um)
        modifier = (wl_um / nw_um) ** params['beta']
        return params['scale'] * bb * modifier

    @override
    def to_dict(self) -> dict:
        return {'type': 'ModifiedBlackbody'}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> ModifiedBlackbody:
        return cls()


@_register
class AttenuatedBlackbody(ContinuumForm):
    """Dust-attenuated blackbody continuum.

    Evaluates
    ``scale * B_λ(T) / B_λ(nw,T) * exp(-tau_v * [(λ/lambda_ext)^alpha - (nw/lambda_ext)^alpha])``.

    Extinction is normalized at ``norm_wav`` so that *scale*
    represents the **observed** (attenuated) flux there.  Negative *alpha*
    gives steeper extinction at short wavelengths (typical dust law).
    Wavelength parameters may be in any unit; automatic unit conversion
    to microns is applied internally.

    **Rest-frame parametrization.**  The Planck function and the extinction
    curve are both evaluated at ``λ_obs / (1 + z_sys)``, so ``temperature`` is
    the rest-frame temperature and ``tau_v`` is the optical depth at *rest-frame*
    ``lambda_ext`` (the dust is assumed to sit at the source).  Neither depends
    on the source redshift.  ``scale`` remains the *observed* flux density at
    ``norm_wav``.

    Parameters
    ----------
    lambda_ext : astropy.units.Quantity
        Reference wavelength for the extinction law. Must be
        :class:`~astropy.units.Quantity` with any length unit — it will
        be converted automatically.  Defaults to  ``5500 * u.AA``.

    Notes
    -----
    ``lambda_ext`` is a *static* configuration parameter (not
    sampled).  It is stored in microns internally; evaluation wavelengths are
    converted to rest-frame microns from the ``wl_unit`` and ``z_sys`` passed to
    :meth:`evaluate`.

    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — Observed continuum flux at ``norm_wav``
      (in units of ``continuum_scale``).
      Default prior: ``Uniform(0, 10)``.
    * ``temperature`` — Rest-frame blackbody temperature in Kelvin.
      Default prior: ``Uniform(100, 50000)``.
    * ``tau_v`` — Optical depth at rest-frame ``lambda_ext``.
      Default prior: ``Uniform(0, 5)``.
    * ``alpha`` — Dust extinction power-law index (negative = steeper at
      short λ).  Default prior: ``Uniform(-2, 0)``.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.

    """

    def __init__(self, lambda_ext: u.Quantity = 5500 * u.AA) -> None:
        if isinstance(lambda_ext, u.Quantity):
            self._lambda_ext: u.Quantity = _ensure_wavelength(
                lambda_ext, 'lambda_ext', ndim=0
            )
        else:
            raise ValueError(
                f'lambda_ext must be an astropy Quantity with length units, got {lambda_ext}'
            )
        # Float used in evaluate().
        self._lambda_ext_um: float = float(self._lambda_ext.to(u.um).value)

    @property
    def lambda_ext(self) -> u.Quantity:
        """Extinction reference wavelength as an astropy Quantity."""
        return self._lambda_ext

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'temperature', 'tau_v', 'alpha', 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'temperature': Uniform(100, 50000),
            'tau_v': Uniform(0, 5),
            'alpha': Uniform(-2, 0),
            'norm_wav': Fixed(region_center),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'temperature': (False, u.K),
            'tau_v': (False, None),
            'alpha': (False, None),
            'norm_wav': (False, wl_unit),
        }

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # LSF convolution is not supported for AttenuatedBlackbody.
        wl_um, nw_um = self._rest_frame_um(
            wavelength, params['norm_wav'], z_sys, wl_unit
        )
        bb = planck_function(wl_um, params['temperature'], nw_um)
        ext_data = (wl_um / self._lambda_ext_um) ** params['alpha']
        ext_pivot = (nw_um / self._lambda_ext_um) ** params['alpha']
        extinction = jnp.exp(-params['tau_v'] * (ext_data - ext_pivot))
        return params['scale'] * bb * extinction

    @override
    def to_dict(self) -> dict:
        return {'type': 'AttenuatedBlackbody', 'lambda_ext': self.lambda_ext}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> AttenuatedBlackbody:
        return cls(lambda_ext=d.get('lambda_ext', 0.55))

    @override
    def __repr__(self) -> str:
        return f'AttenuatedBlackbody(lambda_ext={self.lambda_ext})'


@_register
class Template(ContinuumForm):
    """Interpolated spectral template continuum.

    Loads one or more template spectra from a file readable by
    :func:`astropy.table.Table.read`.  The file must contain a wavelength
    column (identified by its physical unit) and one or more flux columns.
    Each flux column becomes a separate scale parameter named
    ``{column}_scale``.

    The template is evaluated by linearly interpolating each column in the
    rest frame and normalising so that ``{col}_scale`` equals the flux at
    ``norm_wav``:

    .. code-block:: text

        F(λ) = Σ_i  {col_i}_scale * T_i(λ_rest) / T_i(norm_wav_rest)

    where ``λ_rest = λ_obs / (1 + z_sys)``.

    Parameters
    ----------
    path : str or Path
        Path to the template file.  Any format supported by
        :func:`~astropy.table.Table.read` is accepted (FITS, ECSV, …).
    wavelength_colname : str, optional
        Name of the wavelength column.  If omitted, the column whose unit
        has ``physical_type == 'length'`` is used; raises if the result is
        ambiguous.
    usecols : list or tuple of str, optional
        Flux columns to load.  Defaults to all non-wavelength columns.
        Raises if any requested column is absent.

    Notes
    -----
    The wavelength column must carry an astropy unit with
    ``physical_type == 'length'``.  Flux columns without units, or with
    units that are not spectral flux density (f_lambda), produce a
    :class:`UserWarning` but are still accepted.

    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``{col}_scale`` — Template amplitude at ``norm_wav``, one per column.
      Default prior: ``Uniform(0, 2)``.
    * ``norm_wav`` — Rest-frame reference wavelength (shared across all
      columns).  Default prior: ``Fixed(region_center_rest)``.

    **LSF convolution behaviour:**

    In *analytic* mode the ``lsf_fwhm`` argument is ignored — the template
    returns raw interpolated values with no convolution applied.  In
    *convolution* mode (``integration_mode='convolution'``) the full
    numerical LSF kernel is applied externally by the model, but the kernel
    assumes the template is intrinsically unresolved.  Templates that
    already carry native spectral resolution (e.g. stellar population models
    convolved to a library resolution) will be further broadened by the
    instrument LSF, producing an effective resolution equal to the
    convolution of both.  Use a template whose native resolution is well
    below the instrument LSF, or deconvolve it beforehand, to avoid
    over-convolution.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        wavelength_colname: str | None = None,
        usecols: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        import warnings
        from pathlib import Path as _Path

        from astropy.table import Table

        self._path = _Path(path)
        self._wavelength_colname = wavelength_colname
        self._usecols_arg = tuple(usecols) if usecols is not None else None

        table = Table.read(self._path)

        # --- identify wavelength column ---
        if wavelength_colname is not None:
            if wavelength_colname not in table.colnames:
                msg = (
                    f"wavelength_colname '{wavelength_colname}' not found in "
                    f'{self._path}. Available columns: {table.colnames}'
                )
                raise ValueError(msg)
            wl_col = wavelength_colname
        else:
            length_cols = [
                c
                for c in table.colnames
                if getattr(table[c], 'unit', None) is not None
                and u.Unit(table[c].unit).is_equivalent(u.m)
            ]
            if len(length_cols) == 0:
                msg = (
                    f'No column with a length unit found in {self._path}. '
                    'Set wavelength_colname explicitly.'
                )
                raise ValueError(msg)
            if len(length_cols) > 1:
                msg = (
                    f'Multiple length-unit columns in {self._path}: {length_cols}. '
                    'Set wavelength_colname explicitly.'
                )
                raise ValueError(msg)
            wl_col = length_cols[0]

        # --- wavelength array ---
        wl_col_data = table[wl_col]
        if not hasattr(wl_col_data, 'unit') or wl_col_data.unit is None:
            msg = f"Wavelength column '{wl_col}' has no unit."
            raise ValueError(msg)
        self._lam_qty: u.Quantity = u.Quantity(
            np.asarray(wl_col_data), unit=wl_col_data.unit
        )
        if not np.all(np.diff(self._lam_qty.value) > 0):
            msg = f"Wavelength column '{wl_col}' is not strictly monotonically increasing."
            raise ValueError(msg)

        # --- flux columns ---
        remaining = [c for c in table.colnames if c != wl_col]
        if usecols is not None:
            missing = [c for c in usecols if c not in table.colnames]
            if missing:
                msg = (
                    f'usecols columns not found in {self._path}: {missing}. '
                    f'Available columns: {table.colnames}'
                )
                raise ValueError(msg)
            flux_cols = list(usecols)
        else:
            flux_cols = remaining

        if len(flux_cols) == 0:
            msg = f'No flux columns found in {self._path} after excluding the wavelength column.'
            raise ValueError(msg)

        # --- unit warnings and NaN/inf checks ---
        _flam_ref = u.Unit('erg s-1 cm-2 AA-1')
        for col in flux_cols:
            col_data = table[col]
            col_unit = getattr(col_data, 'unit', None)
            if col_unit is None or str(col_unit) in ('', 'None'):
                warnings.warn(
                    f"Template column '{col}' in {self._path} has no units. "
                    'Assuming f_lambda (spectral flux density per wavelength). '
                    'scale parameters will be in units of continuum_scale.',
                    UserWarning,
                    stacklevel=2,
                )
            elif not u.Unit(col_unit).is_equivalent(_flam_ref):
                warnings.warn(
                    f"Template column '{col}' has unit '{col_unit}'. "
                    'Expected f_lambda (spectral flux density per wavelength).',
                    UserWarning,
                    stacklevel=2,
                )
            arr = np.asarray(col_data, dtype=float)
            if not np.all(np.isfinite(arr)):
                msg = f"Template column '{col}' contains NaN or inf values."
                raise ValueError(msg)

        lam_arr = self._lam_qty.to(u.um).value
        if not np.all(np.isfinite(lam_arr)):
            msg = f"Wavelength column '{wl_col}' contains NaN or inf values."
            raise ValueError(msg)

        self._flux_cols: list[str] = flux_cols
        self._flam_arrays: dict[str, np.ndarray] = {
            col: np.asarray(table[col], dtype=float) for col in flux_cols
        }

        # set by _prepare()
        self._lam_um: np.ndarray | None = None
        self._rest_low_um: float = 0.0
        self._flam_eval: Array | None = None
        self._lam_eval: Array | None = None

    # ------------------------------------------------------------------
    # ContinuumForm interface
    # ------------------------------------------------------------------

    @override
    def param_names(self) -> tuple[str, ...]:
        return (*[f'{c}_scale' for c in self._flux_cols], 'norm_wav')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        priors: dict[str, Prior] = {}
        for col in self._flux_cols:
            priors[f'{col}_scale'] = Uniform(0, 2)
        priors['norm_wav'] = Fixed(region_center)
        return priors

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        d: dict[str, tuple[bool, u.UnitBase | None]] = {}
        for col in self._flux_cols:
            d[f'{col}_scale'] = (True, flux_unit)
        d['norm_wav'] = (False, wl_unit)
        return d

    @override
    def _prepare(self, low: u.Quantity, high: u.Quantity) -> None:
        """Convert template to microns and validate wavelength coverage."""
        self._lam_um = self._lam_qty.to(u.um).value
        self._rest_low_um = float(low.to(u.um).value)
        rest_high_um = float(high.to(u.um).value)

        # Use a small relative tolerance to absorb floating-point rounding from
        # unit conversions (e.g. 9000 AA * 1e-4 µm/AA = 0.9000000000000001 µm).
        _rtol = 1e-9
        if self._lam_um[0] > self._rest_low_um * (1.0 + _rtol):
            msg = (
                f'Template wavelength grid starts at {self._lam_um[0]:.4f} µm '
                f'but region lower bound is {low.to(u.um):.4f}. '
                'Template does not cover the full region.'
            )
            raise ValueError(msg)
        if self._lam_um[-1] < rest_high_um * (1.0 - _rtol):
            msg = (
                f'Template wavelength grid ends at {self._lam_um[-1]:.4f} µm '
                f'but region upper bound is {high.to(u.um):.4f}. '
                'Template does not cover the full region.'
            )
            raise ValueError(msg)

        # Stack flux arrays: shape (N_cols, N_lam)
        self._flam_eval = jnp.array(
            np.stack([self._flam_arrays[c] for c in self._flux_cols], axis=0)
        )
        self._lam_eval = jnp.array(self._lam_um)

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        # lsf_fwhm is intentionally ignored: Template returns raw interpolated
        # values. In analytic mode no LSF convolution is applied. In convolution
        # mode the full numerical LSF kernel is applied externally by the caller,
        # which assumes the template is intrinsically unresolved — templates with
        # native spectral resolution will be further convolved by the instrument
        # LSF, producing an effective resolution equal to the convolution of both.
        # Convert observed-frame wavelength to rest-frame microns.
        # obs_low = rest_low_canonical * (1 + z_sys), and _rest_low_um is
        # rest_low in microns, so wavelength * _rest_low_um / obs_low gives
        # rest-frame microns regardless of the canonical wavelength unit.
        assert self._flam_eval is not None and self._lam_eval is not None, (
            'Template._prepare() must be called before evaluate(). '
            'Wrap the Template in a ContinuumRegion to trigger _prepare().'
        )
        wl = jnp.asarray(wavelength)
        scale = self._rest_low_um / obs_low
        lam_rest_um = wl * scale
        norm_wav_rest_um = params['norm_wav'] * scale

        total = jnp.zeros_like(wl)
        for i, col in enumerate(self._flux_cols):
            flam_row = self._flam_eval[i]
            t_at_lam = jnp.interp(lam_rest_um, self._lam_eval, flam_row)
            t_at_norm = jnp.interp(norm_wav_rest_um, self._lam_eval, flam_row)
            total = total + params[f'{col}_scale'] * t_at_lam / t_at_norm
        return total

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @override
    def to_dict(self) -> dict:
        d: dict = {'type': 'Template', 'path': str(self._path)}
        if self._wavelength_colname is not None:
            d['wavelength_colname'] = self._wavelength_colname
        if self._usecols_arg is not None:
            d['usecols'] = list(self._usecols_arg)
        return d

    @classmethod
    @override
    def from_dict(cls, d: dict) -> Template:
        return cls(
            d['path'],
            wavelength_colname=d.get('wavelength_colname'),
            usecols=d.get('usecols'),
        )

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Template):
            return NotImplemented
        return (
            self._path == other._path
            and self._wavelength_colname == other._wavelength_colname
            and self._usecols_arg == other._usecols_arg
        )

    @override
    def __hash__(self) -> int:
        return hash(
            (
                type(self).__name__,
                self._path,
                self._wavelength_colname,
                self._usecols_arg,
            )
        )

    @override
    def __repr__(self) -> str:
        cols = ', '.join(self._flux_cols)
        return f'Template({self._path.name!r}, columns=[{cols}])'


# ---------------------------------------------------------------------------
# DLA + power-law physical constants (precomputed at import time)
# ---------------------------------------------------------------------------

_LYA: Quantity = 1215.67 * u.AA
_LYA_AA: float = float(_LYA.to(u.AA).value)
_LYA_KM: float = float(_LYA.to(u.km).value)
# Values from NIST ASD (Wiese & Fuhr 2009, J. Phys. Chem. Ref. Data, 38, 565)
_A_LYA: float = 6.2649e8  # Einstein A coefficient, s^-1
_F_LYA: float = 0.41641  # absorption oscillator strength
# Cross-section amplitude (cm^2 s^-1)
_K_LYA: float = (
    (_F_LYA * const.e.si**2 / (4 * np.sqrt(np.pi) * const.eps0 * const.m_e * const.c))  # ty: ignore[missing-attribute]
    .to(u.cm**2 / u.s)
    .value
)


_B_MIN_KMS = 1e-2  # km/s; floor on the Doppler parameter in _tau_dla


def _tau_dla(wave_rest_aa: ArrayLike, nhi: ArrayLike, b_kms: ArrayLike) -> Array:
    """Compute the DLA Lyman-alpha optical depth at rest-frame wavelengths.

    The cross-section is evaluated as ``sigma = K_LYA / delta_nu_D * H(a, x)``
    where ``a = A_Lya / (4*pi*delta_nu_D)`` is the dimensionless damping
    parameter and ``H(a, x) = Re[w(x + ia)]`` is computed via
    ``jax.scipy.special.wofz``.

    Parameters
    ----------
    wave_rest_aa : ArrayLike
        Rest-frame wavelengths in Angstroms.
    nhi : ArrayLike
        HI column density in cm^-2.
    b_kms : ArrayLike
        Total Doppler parameter in km s^-1 (turbulent + thermal in quadrature).
        Only its magnitude is used, floored at ``_B_MIN_KMS``.

    Returns
    -------
    Array
        Dimensionless optical depth at each wavelength.
    """
    # b enters as 1/b, so a negative value flips the sign of tau in the line core
    # (exp(-tau) overflows) and zero divides by zero.  Only |b| is physical, and
    # unbounded least-squares fits can wander to either, so guard it here.
    b_kms = jnp.maximum(jnp.abs(b_kms), _B_MIN_KMS)
    # wavelengths cancel: keep in Å; C_KMS/b_kms is also dimensionless
    x = C_KMS * (_LYA_AA - wave_rest_aa) / (wave_rest_aa * b_kms)
    a = _A_LYA * _LYA_KM / (4.0 * jnp.pi * b_kms)
    voigt_h = jnp.real(wofz(cast(Array, x + 1j * a)))
    sigma = _K_LYA * _LYA_KM / b_kms * voigt_h  # cm^2
    return cast(Array, nhi * sigma)  # NHI [cm^-2] * sigma [cm^2]


@_register
class DLAPowerLaw(ContinuumForm):
    """UV power law attenuated by a damped Lyman-alpha (DLA) absorber.

    Evaluates:

    .. code-block:: text

        F(λ_obs) = scale * (λ_obs / norm_wav)^beta * T(λ_rest)

        T = 0                          λ_rest ≤ 1215.67 Å  (Lyman break)
        T = exp(-τ_DLA(λ_rest))       λ_rest > 1215.67 Å

        λ_rest = λ_obs / (1 + z_sys + redshift)

    The Voigt optical depth ``τ_DLA`` uses ``jax.scipy.special.wofz`` with
    the total Doppler parameter ``b = sqrt(b_turb^2 + 2kT/m_p)``.

    This form has no constructor parameters.

    Notes
    -----
    **The** ``redshift`` **parameter is an offset from** ``z_sys``, not an
    absolute redshift.  Unlike emission-line :class:`~unite.line.config.Redshift`
    tokens — which carry the absolute systemic redshift — this parameter
    shifts the DLA absorption feature relative to the galaxy redshift already
    encoded in ``z_sys``.  A value of ``0`` places the DLA at exactly
    ``z_sys``; small positive or negative values allow the absorber to sit
    slightly in front of or behind the galaxy.

    The ``redshift`` slot accepts both a
    :class:`~unite.continuum.config.ContShape` token (independent continuum
    parameter) and a :class:`~unite.line.config.Redshift` token (shared with
    an emission-line redshift).  To share with a line, construct and register
    the :class:`~unite.line.config.LineConfiguration` **before** building the
    :class:`~unite.continuum.config.ContinuumConfiguration` so that the token's
    site name is already set when the continuum config resolves its parameters.
    Note that even when shared, the value is still treated as an *offset* from
    ``z_sys`` inside this form's ``evaluate`` method.

    **Model parameters** (sampled with priors, overridable via
    ``ContinuumRegion(params={...})``):

    * ``scale`` — UV continuum amplitude at ``norm_wav``.
      Default prior: ``Uniform(0, 2)``.
    * ``beta`` — UV power-law slope.
      Default prior: ``Uniform(-3, 0)``.
    * ``norm_wav`` — Reference wavelength.
      Default prior: ``Fixed(region_center)``.
    * ``log_NHI`` — Base-10 logarithm of the HI column density in cm^-2.
      Default prior: ``Uniform(17, 22)``.
    * ``b`` — Total Doppler parameter (turbulent + thermal in quadrature)
      in km s^-1.  Default prior: ``Uniform(10, 200)``.
    * ``redshift`` — DLA redshift offset from ``z_sys``.
      Default prior: ``Uniform(-0.05, 0.05)``.
    """

    @override
    def param_names(self) -> tuple[str, ...]:
        return ('scale', 'beta', 'norm_wav', 'log_NHI', 'b', 'redshift')

    @override
    def default_priors(self, region_center: float = 1.0) -> dict[str, Prior]:
        return {
            'scale': Uniform(0, 2),
            'beta': Uniform(-3, 0),
            'norm_wav': Fixed(region_center),
            'log_NHI': Uniform(17, 22),
            'b': Uniform(10, 200),
            'redshift': Uniform(-0.05, 0.05),
        }

    @override
    def param_units(
        self, flux_unit: u.UnitBase, wl_unit: u.UnitBase
    ) -> dict[str, tuple[bool, u.UnitBase | None]]:
        return {
            'scale': (True, flux_unit),
            'beta': (False, None),
            'norm_wav': (False, wl_unit),
            'log_NHI': (False, None),
            'b': (False, u.km / u.s),
            'redshift': (False, None),
        }

    @override
    def initial_guess(self) -> dict[str, float]:
        # b = 0 divides by zero in the Voigt damping parameter and N_HI = 1 cm^-2
        # is unphysical; start inside the default-prior ranges instead.
        return {'beta': -1.5, 'log_NHI': 20.0, 'b': 50.0}

    @override
    def evaluate(
        self,
        wavelength: ArrayLike,
        center: float,
        params: dict[str, ArrayLike],
        obs_low: float,
        obs_high: float,
        lsf_fwhm: ArrayLike = 0.0,
        z_sys: float = 0.0,
        wl_unit: u.UnitBase | None = None,
    ) -> Array:
        wl = jnp.asarray(wavelength)
        nw = params['norm_wav']
        pl = params['scale'] * (wl / nw) ** params['beta']
        z_dla = z_sys + params['redshift']
        wave_rest_aa = wl * self._unit_factor(u.AA, wl_unit) / (1.0 + z_dla)
        nhi = 10.0 ** params['log_NHI']
        tau = _tau_dla(wave_rest_aa, nhi, params['b'])
        transmission = jnp.where(wave_rest_aa > _LYA_AA, jnp.exp(-tau), 0.0)
        return cast(Array, pl * transmission)

    @override
    def to_dict(self) -> dict:
        return {'type': 'DLAPowerLaw'}

    @classmethod
    @override
    def from_dict(cls, d: dict) -> DLAPowerLaw:
        return cls()
