"""Sparse linear solvers for the (constant) FE-DIC system matrix.

With the modified Gauss-Newton scheme the matrix ``H + a L`` does not change
across iterations, so it is factorised once and reused.
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..backend import PARDISO_AVAILABLE


@cache
def _pardiso_usable() -> bool:
    """Check that pypardiso is installed *and* can load the MKL runtime.

    pypardiso raises on import when MKL is missing; in that case a warning is
    emitted (once, the result is cached) and ``False`` is returned so callers
    fall back to SuperLU.
    """
    if not PARDISO_AVAILABLE:
        return False
    try:
        import pypardiso  # noqa: F401
    except (ImportError, OSError) as e:
        warnings.warn(f"pypardiso unusable ({e}); falling back to SciPy SuperLU", stacklevel=3)
        return False
    return True


class SparseSolver:
    """Linear solver for ``A x = b`` with a fixed sparse ``A`` and many ``b``.

    The expensive part (factorisation, or preconditioner setup for ``cg``) is
    done once in the constructor; :meth:`solve` is then cheap.

    Parameters
    ----------
    A : sparse matrix, shape (n, n)
        System matrix; converted to CSR. Must be symmetric positive definite
        for ``cg``.
    method : {"auto", "pardiso", "splu", "cg"}
        ``"auto"``: PARDISO if usable, else SuperLU. ``"pardiso"``: Intel MKL
        direct solver, multi-threaded. ``"splu"``: SciPy SuperLU direct
        solver. ``"cg"``: Jacobi-preconditioned conjugate gradient, iterative,
        uses little memory (for very large 3D systems).

    Attributes
    ----------
    method : str
        The method actually used (``"auto"`` resolved).

    Raises
    ------
    ValueError
        If ``method`` is unknown.
    """

    def __init__(self, A, method: str = "auto"):
        self.A = sp.csr_matrix(A)
        if method == "auto":
            method = "pardiso" if _pardiso_usable() else "splu"
        self.method = method
        if method == "pardiso":
            import pypardiso

            self._ps = pypardiso.PyPardisoSolver()
            self._ps.factorize(self.A)
        elif method == "splu":
            self._lu = spla.splu(self.A.tocsc())
        elif method == "cg":
            d = self.A.diagonal()
            d[d == 0] = 1.0
            self._M = sp.diags(1.0 / d)
        else:
            raise ValueError(f"unknown solver {method!r}")

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve ``A x = b``.

        Parameters
        ----------
        b : ndarray, shape (n,)
            Right-hand side (converted to float64).

        Returns
        -------
        ndarray, shape (n,)
            The solution ``x``.

        Raises
        ------
        RuntimeError
            With ``cg``, if the iteration hits its limit (``10 n`` iterations)
            before reaching a relative residual of ``1e-10``.
        """
        b =np.asarray(b, dtype=np.float64)
        if self.method == "pardiso":
            return np.asarray(self._ps.solve(self.A, b)).ravel()
        if self.method == "splu":
            return self._lu.solve(b)
        x, info = spla.cg(self.A, b, M=self._M, rtol=1e-10, maxiter=10 * len(b))
        if info > 0:
            raise RuntimeError("CG did not converge")
        return x
