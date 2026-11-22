"""Hyperboloid (Lorentz) model of hyperbolic space, as used by both HRCF (Yang et al., WWW 2022) and LKGR (Chen et al., WSDM 2022).

H^d_K = {x in R^(d+1) : <x, x>_L = -K, x_0 > 0},  <x, y>_L = -x_0 y_0 + sum_i x_i y_i,  curvature -1/K; c = 1/K (both papers' code).
Origin o = (sqrt K, 0, ..., 0). A tangent vector at the origin has time coordinate 0; a "spatial" d-vector v is used as (0, v).

The maps (HRCF Eqs. 3-4, LKGR Eqs. 2-3):
  exp_x(u)  = cosh(||u||_L / sqrt K) x + sqrt K sinh(||u||_L / sqrt K) u / ||u||_L
  log_x(y)  = d(x, y) (y + c <x, y>_L x) / ||y + c <x, y>_L x||_L
  d(x, y)^2 = K arcosh(-<x, y>_L / K)^2
  x (+) y   = exp_x(PT_{o->x}(log_o(y)))             (LKGR Eq. 12: bias addition and the "sum" aggregator)
  M (x) x   = exp_o(M log_o(x))                       (LKGR Eq. 11: Lorentzian linear map)
Numerical safeguards are those of the official code of both papers (identical in the two repositories): cosh / sinh arguments clamped to
[-15, 15], arcosh evaluated in float64, eps = 1e-7 (float32) / 1e-15 (float64) for the arcosh argument and for Minkowski norms,
min_norm = 1e-15, max_norm = 1e6, and the squared distance clamped at 50 ("to avoid nans").
"""
import torch

EPS = {torch.float32: 1e-7, torch.float64: 1e-15}
MIN_NORM = 1e-15
MAX_NORM = 1e6
SQDIST_MAX = 50.0


def cosh(x, clamp=15):
    return x.clamp(-clamp, clamp).cosh()


def sinh(x, clamp=15):
    return x.clamp(-clamp, clamp).sinh()


class _Arcosh(torch.autograd.Function):
    """arcosh(x) = log(x + sqrt(x^2 - 1)) for x >= 1 (computed in float64), derivative 1 / sqrt(x^2 - 1)."""

    @staticmethod
    def forward(ctx, x):
        x = x.clamp(min=1.0 + 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (z + torch.sqrt(z.pow(2) - 1)).clamp_min(1e-15).log().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output / (x ** 2 - 1) ** 0.5


def arcosh(x):
    return _Arcosh.apply(x)


def tangent0(v):
    """Spatial d-vectors -> tangent vectors at the origin, (..., d) -> (..., d + 1) with time coordinate 0."""
    return torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)


def origin(like, c):
    """The origin o = (sqrt K, 0, ..., 0), shaped and typed like `like`."""
    o = torch.zeros_like(like)
    o[..., 0:1] = (1.0 / c) ** 0.5
    return o


def minkowski_dot(x, y, keepdim=True):
    res = (x * y).sum(dim=-1) - 2 * x[..., 0] * y[..., 0]
    return res.unsqueeze(-1) if keepdim else res


def minkowski_norm(u, keepdim=True):
    return torch.sqrt(torch.clamp(minkowski_dot(u, u, keepdim=keepdim), min=EPS[u.dtype]))


def sqdist(x, y, c):
    """Squared geodesic distance of row-aligned points, (..., 1), clamped at 50 as in both papers' code."""
    K = 1.0 / c
    theta = torch.clamp(-minkowski_dot(x, y) / K, min=1.0 + EPS[x.dtype])
    return torch.clamp(K * arcosh(theta) ** 2, max=SQDIST_MAX)


def pairwise_neg_sqdist(x, y, c):
    """Ranking score -d(x_i, y_j)^2 for all pairs, [n, m], WITHOUT the clamp at 50 (a clamp would tie every far candidate and inflate
    strict ranks); computed in float64 so that close candidates stay distinguishable."""
    x, y = x.double(), y.double()
    K = 1.0 / (c.double() if torch.is_tensor(c) else c)
    prod = x @ y.t() - 2 * torch.outer(x[:, 0], y[:, 0])
    theta = torch.clamp(-prod / K, min=1.0)
    return -(K * torch.acosh(theta) ** 2)


def proj(x, c):
    """Puts x on the hyperboloid by recomputing its time coordinate from the spatial ones."""
    K = 1.0 / c
    y_sqnorm = (x[..., 1:] ** 2).sum(dim=-1, keepdim=True)
    return torch.cat([torch.sqrt(torch.clamp(K + y_sqnorm, min=EPS[x.dtype])), x[..., 1:]], dim=-1)


def proj_tan(u, x, c):
    """Projects u on the tangent space at x (sets the time coordinate so that <x, u>_L = 0)."""
    ux = (x[..., 1:] * u[..., 1:]).sum(dim=-1, keepdim=True)
    return torch.cat([ux / torch.clamp(x[..., 0:1], min=EPS[x.dtype]), u[..., 1:]], dim=-1)


def proj_tan0(u):
    return torch.cat([torch.zeros_like(u[..., :1]), u[..., 1:]], dim=-1)


def expmap(u, x, c):
    """exp_x(u): u tangent at x."""
    sqrtK = (1.0 / c) ** 0.5
    theta = torch.clamp(torch.clamp(minkowski_norm(u), max=MAX_NORM) / sqrtK, min=MIN_NORM)
    return proj(cosh(theta) * x + sinh(theta) * u / theta, c)


def logmap(x, y, c):
    """log_x(y): the tangent vector at x pointing to y, of length d(x, y) (the distance is the clamped one, as in the official code)."""
    K = 1.0 / c
    xy = torch.clamp(minkowski_dot(x, y) + K, max=-EPS[x.dtype]) - K
    u = y + xy * x * c
    normu = torch.clamp(minkowski_norm(u), min=MIN_NORM)
    dist = sqdist(x, y, c) ** 0.5
    return proj_tan(dist * u / normu, x, c)


def expmap0(u, c):
    """exp_o(u) of a tangent vector at the origin (its time coordinate is ignored)."""
    sqrtK = (1.0 / c) ** 0.5
    v = u[..., 1:]
    v_norm = torch.clamp(v.norm(p=2, dim=-1, keepdim=True), min=MIN_NORM)
    theta = v_norm / sqrtK
    return proj(torch.cat([sqrtK * cosh(theta), sqrtK * sinh(theta) * v / v_norm], dim=-1), c)


def logmap0(x, c):
    """log_o(x): a tangent vector at the origin (time coordinate 0)."""
    sqrtK = (1.0 / c) ** 0.5
    y = x[..., 1:]
    y_norm = torch.clamp(y.norm(p=2, dim=-1, keepdim=True), min=MIN_NORM)
    theta = torch.clamp(x[..., 0:1] / sqrtK, min=1.0 + EPS[x.dtype])
    return torch.cat([torch.zeros_like(x[..., :1]), sqrtK * arcosh(theta) * y / y_norm], dim=-1)


def ptransp0(x, u, c):
    """Parallel transport of u (tangent at the origin) to the tangent space at x, closed form."""
    sqrtK = (1.0 / c) ** 0.5
    x0, y = x[..., 0:1], x[..., 1:]
    y_norm = torch.clamp(y.norm(p=2, dim=-1, keepdim=True), min=MIN_NORM)
    y_normalized = y / y_norm
    v = torch.cat([-y_norm, (sqrtK - x0) * y_normalized], dim=-1)
    alpha = (y_normalized * u[..., 1:]).sum(dim=-1, keepdim=True) / sqrtK
    return proj_tan(u - alpha * v, x, c)


def ptransp(x, y, u, c):
    """Parallel transport of u from the tangent space at x to that at y (general form; used to check ptransp0)."""
    logxy, logyx = logmap(x, y, c), logmap(y, x, c)
    alpha = minkowski_dot(logxy, u) / torch.clamp(sqdist(x, y, c), min=MIN_NORM)
    return proj_tan(u - alpha * (logxy + logyx), y, c)


def add(x, y, c):
    """x (+) y = exp_x(PT_{o->x}(log_o(y)))  (LKGR Eq. 12)."""
    return expmap(ptransp0(x, logmap0(y, c), c), x, c)


def matvec(m, x, c):
    """m (x) x = exp_o(log_o(x) m^T)  (LKGR Eq. 11); m acts on all d + 1 coordinates, the time row and column are inert."""
    return expmap0(logmap0(x, c) @ m.transpose(-1, -2), c)
