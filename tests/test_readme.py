"""Execute the README Quick Start so documentation drift fails CI.

The snippet is extracted verbatim from ``README.md``.  Only the two things a
test cannot do are patched: reading a real DJA FITS file (replaced by a
synthetic G395M spectrum) and running a full-length MCMC (shortened).
"""

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / 'README.md'

_LOAD = "spec = from_DJA('dja-spectrum.fits', disperser=g395m)"
_MCMC = 'num_warmup=500, num_samples=1000'


def _quickstart() -> str:
    text = README.read_text()
    section = text.split('## Quick Start', 1)[1]
    match = re.search(r'```python\n(.*?)```', section, re.DOTALL)
    assert match, 'No python block found under "Quick Start" in README.md'
    return match.group(1)


def test_readme_quickstart_runs():
    code = _quickstart()
    # Guard the substitutions so the test cannot silently stop patching.
    assert _LOAD in code, 'README load line changed; update tests/test_readme.py'
    assert _MCMC in code, 'README MCMC settings changed; update tests/test_readme.py'

    synthetic = (
        'import numpy as _np\n'
        'from unite.spectrum import from_arrays as _from_arrays\n'
        '_edges = _np.linspace(4.0, 4.4, 801) * u.um\n'
        '_cen = 0.5 * (_edges[1:] + _edges[:-1])\n'
        '_unit = u.erg / u.s / u.cm**2 / u.AA\n'
        '_rng = _np.random.default_rng(0)\n'
        '_flux = (1e-19 + _rng.normal(0, 1e-21, _cen.size)) * _unit\n'
        'spec = _from_arrays(low=_edges[:-1], high=_edges[1:], flux=_flux,\n'
        '    error=_np.full(_cen.size, 1e-21) * _unit, disperser=g395m)'
    )
    code = code.replace(_LOAD, synthetic).replace(
        _MCMC, 'num_warmup=10, num_samples=10'
    )
    exec(compile(code, str(README), 'exec'), {'__name__': 'readme_quickstart'})
