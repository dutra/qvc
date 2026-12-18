# Optional luminosity dependence in the AGN Hubble likelihood

The batched JAX latent-luminosity EIV likelihood defaults to the straight relation.
For AGN-only LCDM or w0wa, add `--agn-relation logcosh` to the usual
`run_nss.py` or `run_smc.py` arguments. Keep `QVC_EIV_TAU_Z_FIXED=0` and
use the corresponding prepared inputs for the shared timescale model.
For the fast NSS selection prediction, specify the same option and use
a selection-off posterior fitted with log-cosh. Straight draws lack the
curvature parameter. Curved sampler outputs get a separate `_logcosh` suffix.

## Model

At each latent absolute magnitude M, with magnitudes expressed numerically in mag,
the conditional mean of log variability amplitude at log timescale t is

$$
E[s\mid M,t] =
\frac{M-M_0-\beta t + b\ln\cosh(M+24)}{\alpha}.
$$

Here s and t use the existing pipeline pivots. The transition width is 1 mag.
The inverse slope at fixed t is $(1+b\tanh(M+24))/\alpha$.
The straight relation is recovered at b = 0. The parameter α sets the local
slope dM/ds at −24 mag. The intercept M₀ is a model coefficient and generally
differs from the magnitude at s = t = 0 for nonzero b.

The samplers use a uniform prior on `eiv_bend` from −0.85 to +0.85,
matching the exploratory search bounds and keeping the relation monotonic.
For direct BatchedLogL calls append `eiv_bend` to the sampled labels or
supply a fixed value in the fixed dictionary. Leave it absent for straight.
The timescale model, scatter and luminosity prior are unchanged.

Both the selection denominator and the true-x numerator use the curved
means. The moment approximation includes the variance and covariance of
the node means. The nodes mode integrates the selection probability for
each latent magnitude separately. The normal density is defined in s at
fixed M and t, so no change-of-variable Jacobian in M is required.

## Scope and checks

This ports the mean relation from the December 16 luminosity experiment.
The sampler retains its existing Gaussian measurement likelihood and selection
table. The experimental posterior recycling and extra survey gates remain
separate. No new fit or preference for curvature is implied.

The regression tests in `tests/test_eiv_logcosh.py` cover the zero-bend
limit, gradients, prior metadata, source mismatch and a one-node check
against a straight relation with analytically shifted magnitudes.
