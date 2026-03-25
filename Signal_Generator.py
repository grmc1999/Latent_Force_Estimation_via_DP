from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
import firedrake as fd


@dataclass
class TimeGrid:
    dt: float
    num_steps: int

    @property
    def values(self) -> np.ndarray:
        return np.arange(self.num_steps) * self.dt
    
class ForcingSignalGenerator:
    """
    Generate synthetic time-dependent forcings for Firedrake function spaces.
    """

    def __init__(self, V: fd.FunctionSpace, dt: float, num_steps: int, seed: Optional[int] = None):
        self.V = V
        self.mesh = V.mesh()
        self.dt = float(dt)
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng(seed)

    def time_values(self) -> np.ndarray:
        return np.arange(self.num_steps) * self.dt

    def _make_function(self, expr, name: str) -> fd.Function:
        fn = fd.Function(self.V, name=name)
        fn.interpolate(expr)
        return fn

    def constant_in_space_sinusoid(
        self,
        amplitude: float = 1.0,
        frequency: float = 1.0,
        phase: float = 0.0,
    ) -> List[fd.Function]:
        """
        f(x,t_n) = A sin(2 pi freq t_n + phase)
        """
        forces = []
        ts = self.time_values()
        for n, t in enumerate(ts):
            value = amplitude * np.sin(2.0 * np.pi * frequency * t + phase)
            fn = fd.Function(self.V, name=f"f_{n}")
            fn.assign(fd.Constant(value))
            forces.append(fn)
        return forces

    def separable_single_mode(
        self,
        amplitude: float = 1.0,
        frequency: float = 1.0,
        phase: float = 0.0,
    ) -> List[fd.Function]:
        """
        1D: f(x,t) = A sin(2 pi freq t + phase) * sin(pi x)
        2D: f(x,y,t) = A sin(2 pi freq t + phase) * sin(pi x) sin(pi y)
        """
        x = fd.SpatialCoordinate(self.mesh)
        gdim = self.mesh.geometric_dimension()

        if gdim == 1:
            spatial = fd.sin(np.pi * x[0])
        elif gdim == 2:
            spatial = fd.sin(np.pi * x[0]) * fd.sin(np.pi * x[1])
        elif gdim == 3:
            spatial = fd.sin(np.pi * x[0]) * fd.sin(np.pi * x[1]) * fd.sin(np.pi * x[2])
        else:
            raise ValueError(f"Unsupported geometric dimension: {gdim}")

        forces = []
        for n, t in enumerate(self.time_values()):
            temporal = amplitude * np.sin(2.0 * np.pi * frequency * t + phase)
            forces.append(self._make_function(temporal * spatial, name=f"f_{n}"))
        return forces

    def separable_multimode(
        self,
        amplitudes: Sequence[float],
        frequencies: Sequence[float],
        phases: Optional[Sequence[float]] = None,
    ) -> List[fd.Function]:
        """
        1D: sum_k a_k(t) sin(k pi x)
        2D: sum_k a_k(t) sin(k pi x) sin(k pi y)
        """
        if phases is None:
            phases = [0.0] * len(amplitudes)

        x = fd.SpatialCoordinate(self.mesh)
        gdim = self.mesh.geometric_dimension()

        forces = []
        for n, t in enumerate(self.time_values()):
            expr = 0.0
            for k, (A, w, p) in enumerate(zip(amplitudes, frequencies, phases), start=1):
                temporal = A * np.sin(2.0 * np.pi * w * t + p)
                if gdim == 1:
                    spatial = fd.sin(k * np.pi * x[0])
                elif gdim == 2:
                    spatial = fd.sin(k * np.pi * x[0]) * fd.sin(k * np.pi * x[1])
                elif gdim == 3:
                    spatial = (
                        fd.sin(k * np.pi * x[0]) *
                        fd.sin(k * np.pi * x[1]) *
                        fd.sin(k * np.pi * x[2])
                    )
                else:
                    raise ValueError(f"Unsupported geometric dimension: {gdim}")
                expr += temporal * spatial

            forces.append(self._make_function(expr, name=f"f_{n}"))
        return forces

    def gaussian_pulse_2d(
        self,
        amplitude: float = 1.0,
        center0: Tuple[float, float] = (0.25, 0.25),
        velocity: Tuple[float, float] = (0.3, 0.2),
        sigma: float = 0.1,
        temporal_frequency: float = 1.0,
    ) -> List[fd.Function]:
        """
        Moving Gaussian source in 2D:
            f(x,y,t) = A sin(2 pi wt) exp(-||[x,y]-c(t)||^2 / (2 sigma^2))
        """
        if self.mesh.geometric_dimension() != 2:
            raise ValueError("gaussian_pulse_2d is only for 2D meshes")

        x = fd.SpatialCoordinate(self.mesh)
        forces = []

        for n, t in enumerate(self.time_values()):
            cx = center0[0] + velocity[0] * t
            cy = center0[1] + velocity[1] * t
            temporal = amplitude * np.sin(2.0 * np.pi * temporal_frequency * t)
            r2 = (x[0] - cx) ** 2 + (x[1] - cy) ** 2
            expr = temporal * fd.exp(-r2 / (2.0 * sigma ** 2))
            forces.append(self._make_function(expr, name=f"f_{n}"))
        return forces

    def random_smooth_basis(
        self,
        n_basis: int = 3,
        amplitude_scale: float = 1.0,
    ) -> List[fd.Function]:
        """
        Random smooth forcing using low-frequency sine basis.
        """
        x = fd.SpatialCoordinate(self.mesh)
        gdim = self.mesh.geometric_dimension()

        coeffs = self.rng.normal(size=(self.num_steps, n_basis))
        forces = []

        for n in range(self.num_steps):
            expr = 0.0
            for k in range(1, n_basis + 1):
                c = amplitude_scale * coeffs[n, k - 1]
                if gdim == 1:
                    expr += c * fd.sin(k * np.pi * x[0])
                elif gdim == 2:
                    expr += c * fd.sin(k * np.pi * x[0]) * fd.sin(k * np.pi * x[1])
                elif gdim == 3:
                    expr += (
                        c
                        * fd.sin(k * np.pi * x[0])
                        * fd.sin(k * np.pi * x[1])
                        * fd.sin(k * np.pi * x[2])
                    )
                else:
                    raise ValueError(f"Unsupported geometric dimension: {gdim}")

            forces.append(self._make_function(expr, name=f"f_{n}"))
        return forces