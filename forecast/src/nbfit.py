"""A negative binomial GLM that matches MASS::glm.nb, so the published model can be compared like for like.

MASS::glm.nb alternates: fit a Poisson-style IRLS GLM at the current theta, re-estimate theta by maximising
the NB likelihood at the current fit, repeat to convergence. statsmodels can do each half but not the loop,
so it is written out here. Same parameterisation as MASS: Var(y) = mu + mu^2 / theta.
"""
import numpy as np
import statsmodels.api as sm
from scipy import optimize, special, stats


def _theta_ml(y, mu, limit=25, eps=1e-8):
    """Maximum-likelihood theta at fixed mu (MASS::theta.ml)."""
    def negll(lt):
        th = np.exp(lt)
        return -np.sum(special.gammaln(th + y) - special.gammaln(th) - special.gammaln(y + 1)
                       + th * np.log(th / (th + mu)) + y * np.log(mu / (th + mu) + 1e-300))
    r = optimize.minimize_scalar(negll, bounds=(np.log(1e-3), np.log(1e6)), method="bounded",
                                 options={"xatol": eps, "maxiter": limit * 10})
    return float(np.exp(r.x))


class NBFit:
    """Fitted model. `.predict(X, offset)` returns mu; `.theta` is the NB dispersion."""

    def __init__(self, res, theta, names):
        self.res, self.theta, self.names = res, theta, names
        self.params = res.params
        self.bse = res.bse
        self.aic = float(-2 * res.llf + 2 * (len(res.params) + 1))      # +1 for theta, as MASS does

    def predict(self, X, offset):
        return np.exp(np.asarray(X, float) @ self.params + np.asarray(offset, float))

    def irr(self):
        import pandas as pd
        lo, hi = self.params - 1.96 * self.bse, self.params + 1.96 * self.bse
        z = self.params / np.where(self.bse > 0, self.bse, np.nan)
        return pd.DataFrame({"term": self.names, "IRR": np.exp(self.params), "lo": np.exp(lo), "hi": np.exp(hi),
                             "p": 2 * stats.norm.sf(np.abs(z))})


def fit_nb(y, X, offset, names=None, maxit=30, tol=1e-6, theta0=None):
    """y count vector, X design matrix (include your own intercept), offset on the log scale."""
    y = np.asarray(y, float); X = np.asarray(X, float); offset = np.asarray(offset, float)
    names = list(names) if names is not None else [f"x{i}" for i in range(X.shape[1])]
    # start from Poisson, as glm.nb does
    res = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit(maxiter=200)
    theta = theta0 or _theta_ml(y, np.maximum(res.fittedvalues, 1e-10))
    for _ in range(maxit):
        res = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=1.0 / theta), offset=offset
                     ).fit(start_params=res.params, maxiter=200)
        new = _theta_ml(y, np.maximum(res.fittedvalues, 1e-10))
        if abs(np.log(new) - np.log(theta)) < tol:
            theta = new
            break
        theta = new
    return NBFit(res, theta, names)
