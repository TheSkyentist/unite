# Continuum Configuration

{class}`~unite.continuum.ContinuumConfiguration` defines wavelength regions where the
continuum is modeled, and attaches a functional form to each region. In analytic mode,
polynomial-based forms are integrated over each pixel and convolved with the Gaussian LSF;
other forms are evaluated at pixel centers (not integrated or convolved), since they vary
slowly enough that sub-pixel variation is negligible. Convolution mode applies the LSF to
every form.

---

## Creating a Continuum Configuration

### Automatic from Line Centers

The easiest approach is the `ContinuumConfiguration.from_lines` class method, 
which automatically creates regions around each set of line centers, 
merges overlapping regions, and assigns the same functional form to every region:

```python
from unite.continuum import ContinuumConfiguration, Linear
from astropy import units as u

lc = LineConfiguration(...)
cc = ContinuumConfiguration.from_lines(
    lc.centers,  # Or any array of wavelenths definign cents.
    width=30_000
    * u.km
    / u.s,  # Total width of each region in velocity units, default is 30,000 km/s
    form=Linear(),  # Functional for in each region, default is Linear which takes no arguments
)
```

### Manual Regions

For full control, define regions explicitly:

```python
from unite.continuum import ContinuumConfiguration, ContinuumRegion, Linear, PowerLaw

regions = [
    ContinuumRegion(6400 * u.AA, 6700 * u.AA, form=Linear()),
    ContinuumRegion(4800 * u.AA, 5100 * u.AA, form=PowerLaw()),
]
cc = ContinuumConfiguration(regions)
```

Regions can be given an optional **name** which is used as the suffix for auto-created
parameter tokens (e.g. `scale_blue`, `beta_blue`). Region names must be unique within
a configuration.

```python
regions = [
    ContinuumRegion(6400 * u.AA, 6700 * u.AA, form=Linear(), name='red'),
    ContinuumRegion(4800 * u.AA, 5100 * u.AA, form=PowerLaw(), name='blue'),
]
# → auto-created params: 'scale_red', 'angle_red', 'scale_blue', 'beta_blue', …
```

You can also pass the form as a **string** instead of an instance — it will be resolved
from the built-in registry:

```python
regions = [
    ContinuumRegion(6400 * u.AA, 6700 * u.AA, form='Linear'),
    ContinuumRegion(4800 * u.AA, 5100 * u.AA, form='PowerLaw'),
]
```

For programmatic access to the registry, use {func}`~unite.continuum.get_form`:

```python
from unite.continuum import get_form

form = get_form('Polynomial', degree=3)
```

### Combining Continuum Configurations

Two Continuum Configurations can be combined with the `+` operator. This is useful for building up a configuration iteratively, or for merging configurations defined in separate YAML files.

```python
cc1 = ContinuumConfiguration.load('continuum1.yaml')
cc2 = ContinuumConfiguration.load('continuum2.yaml')
cc_combined = cc1 + cc2
```

Both configurations must share the same `zorder`; combining configurations with
different zorders raises `ValueError`.

### Removing Regions

Regions can be removed in place by name or by integer index (in wavelength order).
Names and indices can be mixed in the plural form, and indices refer to the order before
removal. If any key is invalid, nothing is removed.

```python
cc.remove_region('blue')
cc.remove_regions(['red', 0])
```

Parameter names already assigned to the remaining regions do not change.

### Depth Ordering (`zorder`)

`ContinuumConfiguration` accepts a `zorder` integer that controls which tau
absorbers attenuate the continuum.  A tau absorber at depth `Z` only absorbs
components with `zorder < Z`.

The default is `zorder=0`, which means any tau line at the default `zorder=1`
will attenuate the continuum (the classic foreground-screen geometry).

```python
# Default: continuum at zorder=0, absorbed by any tau at zorder >= 1
cc = ContinuumConfiguration.from_lines(lc)

# Continuum at zorder=2: a tau absorber at zorder=1 does NOT attenuate the continuum
cc = ContinuumConfiguration.from_lines(lc, zorder=2)

# Manual regions also accept zorder
cc = ContinuumConfiguration(regions, zorder=2)

# Individual regions can override the configuration-level default.  Overlapping
# regions with different zorders are allowed: each is attenuated by its own
# absorbers and the results are summed (e.g. a dust continuum behind a screen
# overlapping a stellar continuum in front of it).
cc = ContinuumConfiguration(
    [
        ContinuumRegion(0.9 * u.um, 1.4 * u.um, form=PowerLaw(), name='stars'),
        ContinuumRegion(
            0.9 * u.um, 1.4 * u.um, form=Blackbody(), name='dust', zorder=2
        ),
    ],
    allow_overlap=True,
)
```

The `zorder` is shown in the configuration header when you print the object:

```
ContinuumConfiguration: 2 region(s), 4 parameter(s), zorder=0
  Range            Unit  Form     Parameters
  ---------------  ----  -------  --------------------
  [6400.0, 6700.0] AA    Linear   scale_red, angle_red
  [4800.0, 5100.0] AA    PowerLaw scale_blue, beta_blue
```

See {ref}`component-depth-ordering-zorder` in the model-building guide for the
full mapping from `zorder` values to physical geometry.

---

## Continuum Parameters and Priors

Each continuum region must be specified with the low and high 
wavelength bounds (as {class}`astropy.units.Quantity`), 
and a functional form. 

Each continuum form generates model parameters with default priors. When a region is added
to a {class}`~unite.continuum.ContinuumConfiguration`, any parameter not explicitly provided
receives an auto-created token with the form's default prior.

As with lines parameters, a shared token is the same parameter in the model.
These are the following token types:

| Token | Role | Unit |
|-------|------|------|
| {class}`~unite.continuum.NormWavelength` | Rest-wavelength at which continuum is scaled | same unit as low bound |
| {class}`~unite.continuum.Scale` | Continuum height at normalization wavelength | internal units |
| {class}`~unite.continuum.ContShape` | Arbitrary profile parameter (β, angle, etc.) | per-parameter basis |

The **normalization wavelength** for each region defaults to the region midpoint (as a
{class}`~unite.prior.Fixed` prior).

:::{note}
Scales are relative to a scale computed based on the spectrum. See Flux and Error Scales in {doc}`build_model` for details.
:::

### Custom Priors on Continuum Parameters

Similar to line parameters, you can override the default priors by passing a dict of continuum tokens.

```python
from unite import continuum
from unite.prior import TruncatedNormal, Uniform, Fixed
from astropy import units as u

region = continuum.ContinuumRegion(
    1.0 * u.um,
    1.5 * u.um,
    form=continuum.PowerLaw(),
    params={
        'scale': continuum.Scale(
            'pl', prior=TruncatedNormal(low=0, high=2.0, loc=1, scale=0.1)
        ),
        'beta': continuum.ContShape('pl', prior=Uniform(-3.0, 0.0)),
        # 'norm_wav' keeps its default Fixed(region_center) prior
    },
)
cc = continuum.ContinuumConfiguration([region])
```

Invalid parameter names are caught when assembling the configuration:

```python
region = continuum.ContinuumRegion(
    1.0 * u.um,
    2.0 * u.um,
    form=continuum.Linear(),
    params={'amplitude': continuum.Scale('amp', prior=Uniform(0, 10))},
)
cc = continuum.ContinuumConfiguration([region])
# Raises ValueError — Linear has no 'amplitude' parameter
```

### Parameter Naming

Each continuum parameter token accepts a semantic label as its first argument. A **type-specific prefix is automatically prepended** to form the final site name:

- `Scale('pl')` → site name `'scale_pl'` (prefix: `scale_`)
- `ContShape('pl')` → site name `'beta_pl'` (prefix: `beta_` for PowerLaw, `angle_` for Linear, etc.)
- `NormWavelength('pl')` → site name `'norm_wav_pl'` (prefix: `norm_wav_`)

Pass **only the semantic label**, not the full prefixed name. Good examples: `'pl'` (power law), `'poly'` (polynomial), `'red'` (red region), `'uv'` (UV region).

Alternatively, **use region names for automatic naming**. If you don't provide explicit tokens, the region's `name` parameter is used as a suffix:

```python
regions = [
    ContinuumRegion(0.9 * u.um, 1.4 * u.um, form=PowerLaw(), name='red')
    # Auto-creates tokens: scale_red, beta_red, norm_wav_red
]
```

### Sharing Parameters Across Regions

Pass the **same** {class}`~unite.prior.Parameter` instance in the `params` dict of multiple
regions. The {class}`~unite.continuum.ContinuumConfiguration` detects shared identity and
creates a single numpyro site, coupling those regions to one sampled value.

This is essential for fitting a global continuum model (e.g. a single power law) across
disjoint spectral windows:

```python
from unite import continuum
from unite.prior import Uniform, Fixed
from astropy import units as u

pl = continuum.PowerLaw()
shared_scale = continuum.Scale('pl', prior=Uniform(0, 10))
shared_beta = continuum.ContShape('pl', prior=Uniform(-5, 5))
shared_nw = continuum.NormWavelength('pl', prior=Fixed(1.25))

cc = continuum.ContinuumConfiguration(
    [
        continuum.ContinuumRegion(
            0.9 * u.um,
            1.4 * u.um,
            form=pl,
            params={'scale': shared_scale, 'beta': shared_beta, 'norm_wav': shared_nw},
        ),
        continuum.ContinuumRegion(
            1.7 * u.um,
            2.5 * u.um,
            form=pl,
            params={'scale': shared_scale, 'beta': shared_beta, 'norm_wav': shared_nw},
        ),
    ]
)
```

---

## Continuum Forms

Each region has a functional form that defines how the continuum varies with wavelength. All
forms share a unified parameter interface: a `norm_wav` parameter (the wavelength at which
the continuum is normalized), a `scale` parameter (the normalization of the continuum), and 
any additional form-specific shape parameters.

Forms have two kinds of configuration:

- **Constructor parameters** — set when you create the form (e.g., polynomial degree, knot
  vector). These are static and define the shape of the functional form.
- **Model parameters** — sampled during inference (e.g., `scale`, `angle`, `temperature`).
  These receive default priors that can be overridden via
  `ContinuumRegion(params={...})`

Here are the built-in forms, their constructor parameters, and their model parameters.
The **LSF** column indicates whether analytic LSF convolution is applied when the
model is evaluated with the instrument's line-spread function:

| Form | Constructor args | Additional Model parameters | LSF |
|------|------------------|-----------------------------|-----|
| `Linear` | — | `angle` | Yes (exact) |
| `Polynomial` | `degree` | `c1`…`cN` | Yes (exact) |
| `Chebyshev` | `order`, `stretch` | `c1`…`cN` | Yes (exact) |
| `Legendre` | `order` | `p1`…`pN` | Yes (exact) |
| `Bernstein` | `degree`, `stretch` | `c1`…`cN` | Yes (exact) |
| `PowerLaw` | — | `beta` | No |
| `DLAPowerLaw` | — | `beta`, `log_NHI`, `b`, `redshift` | No |
| `BSpline` | `knots`, `degree` | `c1`… | No |
| `Blackbody` | — | `temperature` | No |
| `ModifiedBlackbody` | — | `temperature`, `beta` | No |
| `AttenuatedBlackbody` | `lambda_ext` | `temperature`, `tau_ext`, `alpha` | No |
| `Template` | `path`, `wavelength_colname`, `usecols` | `{col}_scale`, `norm_wav` | See warning |

Forms marked **Yes (exact)** are polynomial-based and have their coefficients
analytically convolved with the Gaussian LSF before evaluation — a
polynomial convolved with a Gaussian is still a polynomial of the same
degree, so no extra basis functions are needed. See
{doc}`/derivations/polynomial` for the derivation of the coefficient
transform. Forms marked **No** ignore the LSF — their curvature is assumed
to vary slowly enough that the unconvolved value is a good approximation at
the spectral resolution of most instruments. For `BSpline`, the
non-polynomial basis makes analytic convolution impractical; for `PowerLaw`
and the blackbody family, the nonlinear functional forms do not admit
closed-form convolution. `Template` is a special case: it is never
analytically convolved (raw interpolated values are returned regardless of
the `lsf_fwhm` argument), and its behaviour in convolution mode depends on
the template's native spectral resolution — see the warning in the
[Template section](#template) below.


### Linear

$f(\lambda) = \text{scale} + \tan(\theta) \times (\lambda - \lambda_\text{norm})$

```python
from unite.continuum import Linear

form = Linear()
```

Model parameters: `scale`, `angle`.

### PowerLaw

$f(\lambda) = \text{scale} \times (\lambda / \lambda_\text{norm})^\beta$

```python
from unite.continuum import PowerLaw

form = PowerLaw()
```

Model parameters: `scale`, `beta`.

### Polynomial

$f(\lambda) = \text{scale} + c_1 x + c_2 x^2 + \ldots$ where $x = \lambda - \lambda_\text{norm}$

```python
from unite.continuum import Polynomial

form = Polynomial(degree=2)  # quadratic
```

Constructor parameter: `degree` (default 1).

Model parameters: `scale`, `c1`, `c2`, .... `cn` where `n` is the degree.

### Chebyshev

Chebyshev (first-kind) polynomial expansion. Guarantees orthogonality and better numerical stability.
The x-coordinate is normalized to $[-1, 1]$ and then scaled by `stretch`.

:::{note}
Exercise extreme caution when using non-unity `stretch`, especially less than one.
This can lead to large instability outside the nominal range.
:::

```python
from unite.continuum import Chebyshev

form = Chebyshev(order=3, stretch=1)  # half_width in same units as region bounds
```

Constructor parameters: `order` (default 2), `stretch` (default 1.0)

Model parameters: `scale`, `c1`, `c2`, .... `cn` where `n` is the degree.

### DLAPowerLaw

UV power law attenuated by a damped Lyman-alpha (DLA) system, with a hard Lyman break:

$$
F(\lambda_\text{obs}) = \text{scale} \times \left(\frac{\lambda_\text{obs}}{\lambda_\text{norm}}\right)^\beta \times T(\lambda_\text{rest})
$$

$$
T = \begin{cases} 0 & \lambda_\text{rest} \leq 1215.67\,\text{Å} \\ \exp(-\tau_\text{DLA}) & \lambda_\text{rest} > 1215.67\,\text{Å} \end{cases}
$$

where $\lambda_\text{rest} = \lambda_\text{obs} / (1 + z_\text{sys} + \delta z)$ and $\tau_\text{DLA}$ is the Voigt optical depth computed via the Humlicek W4 Faddeeva approximation.

```python
from unite.continuum import DLAPowerLaw

form = DLAPowerLaw()
```

Model parameters: `scale`, `beta`, `log_NHI`, `b`, `redshift`.

| Parameter | Description | Default prior |
|-----------|-------------|---------------|
| `scale` | UV continuum amplitude at `norm_wav` | `Uniform(0, 2)` |
| `beta` | UV power-law slope | `Uniform(-3, 0)` |
| `norm_wav` | Reference wavelength | `Fixed(region_center)` |
| `log_NHI` | Base-10 log HI column density (cm⁻²) | `Uniform(17, 22)` |
| `b` | Total Doppler parameter (km s⁻¹); turbulent + thermal in quadrature | `Uniform(10, 200)` |
| `redshift` | DLA redshift **offset from** `z_sys` | `Uniform(-0.05, 0.05)` |

:::{important}
**`redshift` is an offset from `z_sys`, not an absolute redshift.** A value of `0` places the DLA
exactly at the galaxy systemic redshift. Small positive or negative values shift the absorber in
front of or behind the galaxy. This is the same convention as emission-line
{class}`~unite.line.config.Redshift` tokens, which are also offsets from the `redshift` given to
`Spectra` (a line's observed center is `λ_rest · (1 + z_sys + z_line)`); that is what makes it
meaningful to share one token between a line and a DLA.
:::

#### Sharing the DLA redshift with a line redshift

The `redshift` slot accepts both a {class}`~unite.continuum.ContShape` token (independent
continuum parameter) and a {class}`~unite.line.config.Redshift` token (shared with a line
system redshift). To share, construct the {class}`~unite.line.config.LineConfiguration`
**before** building the {class}`~unite.continuum.ContinuumConfiguration`, so the token's
site name is already set when the continuum resolves its parameters.

```python
from unite import line, continuum
from unite.prior import Uniform, Fixed
from astropy import units as u

# 1. Define the shared redshift token on the line config first.  Like every Redshift
#    token it is an *offset* from the `redshift` given to Spectra (z_sys), not an
#    absolute redshift, so its prior is centered on zero.
z_galaxy = line.Redshift('galaxy', prior=Uniform(-0.01, 0.01))
lc = line.LineConfiguration()
lc.add_line('Lya', 1215.67 * u.AA, redshift=z_galaxy, fwhm_gauss=line.FWHM('lya'))

# 2. Place the same token in the DLA 'redshift' slot.
#    The value received by DLAPowerLaw.evaluate() is treated as a *delta-z* from z_sys,
#    so sharing z_galaxy here means the DLA sits at exactly the galaxy redshift.
dla_region = continuum.ContinuumRegion(
    0.8 * u.um,
    0.9 * u.um,
    form=continuum.DLAPowerLaw(),
    params={
        'redshift': z_galaxy,  # shared with line config
        'log_NHI': continuum.ContShape('NHI', prior=Uniform(20, 22)),
        'b': continuum.ContShape('b_dla', prior=Uniform(10, 100)),
        'norm_wav': continuum.NormWavelength('uv', prior=Fixed(0.85)),
    },
)
cc = continuum.ContinuumConfiguration([dla_region])
```

If you want the DLA to float independently from the galaxy redshift, use a
{class}`~unite.continuum.ContShape` token instead:

```python
dla_region = continuum.ContinuumRegion(
    0.8 * u.um,
    0.9 * u.um,
    form=continuum.DLAPowerLaw(),
    params={'redshift': continuum.ContShape('dz', prior=Uniform(-0.02, 0.02))},
)
```

### Clamped BSpline

B-spline continuum with a user-defined knot vector. Spline is automatically clamped at the region edges. 
Therefore all knots should be within the region bounds.

```python
import jax.numpy as jnp
from unite.continuum import BSpline

# Knots (ends are automatically clamped)
knots = jnp.array([4050, 5000] * u.AA)
form = BSpline(knots=knots, degree=3)
```

Constructor parameters: `knots` (knot vector), `degree` (default 3 for cubic).

Model parameters: `scale`, `c1`, `c2`, .... `cn` where `n` is the degree.

### Legendre

Legendre polynomial expansion on $[-1, 1]$.

:::{note}
`scale` here means the **mean continuum level** over the region — not the value at a reference
wavelength. Because $P_1, P_2, \ldots$ each integrate to zero over $[-1, 1]$, the higher-order
parameters `p1, p2, ...` are pure shape perturbations with no net effect on the mean flux.
This differs from every other polynomial form where `scale` is the value at `norm_wav`.
There is no `norm_wav` parameter for this form.
:::

Unlike `Chebyshev`, `scale` may be negative (e.g. for regions dominated by calibration artefacts); set the prior accordingly with `Uniform(-2, 2)`.

```python
from unite.continuum import Legendre

form = Legendre(order=3)
```

Constructor parameter: `order` (default 2).

Model parameters: `scale`, `p1`, `p2`, ..., `pN` where `N` is the order.

### Bernstein

Bernstein polynomial basis. 
The x-coordinate is normalised to $[-1, 1]$, scaled by `stretch`, then shifted to $[0, 1]$ assuming it was still $[-1, 1]$ after stretching. **Guaranteed positive** when all coefficients are positive.

```python
from unite.continuum import Bernstein

form = Bernstein(degree=4, stretch=1)
```

Constructor parameters: `degree` (default 4), `stretch` (default 1.0, same caveats as Chebyshev).

Model parameters: `scale`, `c1`, `c2`, .... `cn` where `n` is the degree.

### Blackbody

Planck function normalised at a reference wavelength:
$f(\lambda) = \text{scale} \times B_\lambda(T) / B_{\lambda_\text{norm}}, T)$

```python
from unite.continuum import Blackbody

form = Blackbody()
```

Model parameters: `scale`, `temperature`.

`temperature` is the **rest-frame** temperature: the Planck function is evaluated at
$\lambda_\text{obs}/(1+z)$ with $z$ the `redshift` given to `Spectra`, so the fitted value does
not depend on the source redshift (an observed-frame fit would return $T/(1+z)$).
`scale` is still the **observed** flux density at `norm_wav`.

When fitting a single blackbody across disjoint spectral windows, share a
{class}`~unite.continuum.ContinuumNormalizationWavelength` token to enforce a consistent
reference wavelength — see [Sharing Parameters](#sharing-parameters-across-regions).

### ModifiedBlackbody

Blackbody with a power-law modifier:
$f(\lambda) = \text{scale} \times \times B_\lambda(T) / B_{\lambda_\text{norm}}, T) \times (\lambda / \lambda_\text{norm})^\beta$

```python
from unite.continuum import ModifiedBlackbody

form = ModifiedBlackbody()
```

Model parameters: `scale`, `temperature`, `beta`.

Setting $\beta = 0$ recovers a pure {class}`~unite.continuum.Blackbody`. `temperature` is the
rest-frame temperature, as for `Blackbody`.

### AttenuatedBlackbody

Dust-attenuated blackbody with a power-law extinction curve:  
$f(\lambda) = \text{scale} \times B_\lambda(T) / B_{\lambda_\text{norm}}, T) \times \exp\!\bigl(-\tau_{\text{ext}} [(\lambda/\lambda_{\text{ext}})^\alpha - (\lambda_\text{norm}/\lambda_{\text{ext}})^\alpha]\bigr)$

Extinction is normalised at `norm_wav`, so `scale` is the **observed**
(attenuated) flux there. As for `Blackbody`, `temperature` is the rest-frame temperature, and the
extinction curve is evaluated at rest-frame wavelengths, so the optical depth is that at the
*rest-frame* `lambda_ext`.

```python
from unite.continuum import AttenuatedBlackbody
from astropy import units as u

form = AttenuatedBlackbody()  # default: lambda_V = 0.55 μm (V band)
form = AttenuatedBlackbody(lambda_ext=4400 * u.AA)  # B Band
```

Constructor parameter: `lambda_ext` — extinction reference wavelength (default 0.55 μm).
Accepts a bare float (interpreted as microns) or an {class}`astropy.units.Quantity` with any length unit.

Model parameters: `scale`, `temperature`, `tau_ext`, `alpha`.

### Template

Load a user-supplied spectrum as a continuum component. The file must be readable by
[`astropy.table.Table.read`](https://docs.astropy.org/en/stable/io/unified.html) and
must contain one column with a length unit (the wavelength column) and one or more flux
columns. Each flux column becomes an independent amplitude parameter `{col}_scale`,
normalised so that `{col}_scale` equals the flux of that column at `norm_wav`.

```python
from unite.continuum import Template

form = Template('path/to/template.fits')
# select columns explicitly
form = Template(
    'template.ecsv', wavelength_colname='wave', usecols=['wave', 'flux_a', 'flux_b']
)
```

Constructor parameters:
- `path` — path to the template file
- `wavelength_colname` — wavelength column name (auto-detected by unit if omitted)
- `usecols` — list of columns to load (all columns loaded if omitted)

Model parameters: `{col}_scale` (one per flux column), `norm_wav`.

The template is evaluated in the rest frame via linear interpolation and must cover the
full continuum region after redshifting.

:::{warning}
**LSF convolution is not applied to `Template` in analytic mode.**

`Template.evaluate()` ignores the `lsf_fwhm` argument and returns raw interpolated
values — no convolution with the instrument line-spread function is performed. This
is generally acceptable when the template resolution is much higher than the instrument
(effectively unresolved at the pixel scale), but the model does not account for any LSF
broadening of template features.

In convolution mode (`integration_mode='convolution'`) the full numerical LSF kernel is
applied to the template along with all other model components. However, the kernel
assumes the template is intrinsically unresolved. If the template already has native
spectral resolution (e.g. a stellar population model convolved to some library
resolution), the instrument LSF is applied on top, and the effective resolution of the
template component will be the convolution of both. To avoid over-convolution, either
use a high-resolution template whose native resolution is well below the instrument LSF,
or deconvolve the template before use.
:::

---

## Serialization

{class}`~unite.continuum.ContinuumConfiguration` supports standalone YAML serialization:

```python
cc.save('continuum.yaml')
cc2 = ContinuumConfiguration.load('continuum.yaml')
```

See {doc}`serialization` for the full workflow and YAML format examples.
