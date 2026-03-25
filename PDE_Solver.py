from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import firedrake as fd
import torch
import numpy as np

from typing import Optional, List, Tuple, Dict, Any, Callable

class FiredrakeTimeStepper(ABC):
    """
    Abstract differentiable Firedrake time-stepper.

    A subclass must define:
      - function space
      - boundary conditions
      - variational residual for one time step
    """

    def __init__(
        self,
        mesh: fd.MeshGeometry,
        dt: float,
        solver_parameters: Optional[dict] = None,
        point_evaluator: np.ndarray = None,
    ):
        self.mesh = mesh
        self.dt = fd.Constant(dt)
        self.solver_parameters = solver_parameters or {}

        self.V = self.build_function_space(mesh)
        self.bcs = self.build_bcs()
        self.point_evaluator = point_evaluator

        if isinstance(self.point_evaluator, np.ndarray):
            self.evaluation_shape = self.point_evaluator.shape
            vom = fd.VertexOnlyMesh(
                                    mesh,
                                    self.point_evaluator.reshape(-1,mesh.geometric_dimension()),
                                    reorder = False
                                    )
            self.P0DG = fd.FunctionSpace(vom, "DG", 0)

    @abstractmethod
    def build_function_space(self, mesh: fd.MeshGeometry):
        ...

    @abstractmethod
    def build_bcs(self):
        ...

    @abstractmethod
    def residual(self, u_np1: fd.Function, u_n: fd.Function, f_n: fd.Function):
        """
        Return the weak residual F(u_{n+1}; v, u_n) = 0 for one implicit step.
        """
        ...

    def step(self, u_n: fd.Function, f_n: fd.Function) -> fd.Function:
        """
        Pure Firedrake step: u_n -> u_{n+1}
        """
        u_np1 = fd.Function(self.V, name="u_np1")
        F = self.residual(u_np1, u_n, f_n)
        fd.solve(
            F == 0,
            u_np1,
            bcs=self.bcs,
            solver_parameters=self.solver_parameters,
        )
        return u_np1

    def build_torch_step_operator(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Build a PyTorch-callable operator corresponding to one Firedrake step.

        The control is u_n, and the output is u_{n+1}.
        """
        fd.adjoint.continue_annotation()
        u_n = fd.Function(self.V, name="u_n")
        u_np1 = fd.Function(self.V, name="u_np1_state")
        f = fd.Function(self.V, name="force")

        F = self.residual(u_np1, u_n, f)
        fd.solve(
            F == 0,
            u_np1,
            bcs=self.bcs,
            solver_parameters=self.solver_parameters,
        )
        if isinstance(self.point_evaluator, np.ndarray):
            u_np1 = fd.assemble(fd.interpolate(u_np1, self.P0DG))

        # Reduced functional whose "output" is the field u_{n+1}
        red = fd.adjoint.ReducedFunctional(u_np1,
                                           [
                                               fd.adjoint.Control(u_n),
                                               fd.adjoint.Control(f),
                                            ]
                                           )
        fd.adjoint.stop_annotating()
        return fd.ml.pytorch.fem_operator(red)



class LinearDiffusion(FiredrakeTimeStepper):
    """
    Linear time-dependent diffusion PDE:
        du/dt - div(kappa * grad(u)) = f

    Backward Euler in time:
        (u^{n+1} - u^n)/dt - div(kappa * grad(u^{n+1})) = f^{n+1}

    Weak form:
        ((u - u_prev)/dt, v) + (kappa * grad(u), grad(v)) = (f, v)

    Notes
    -----
    - This class is designed to be used inside a differentiable-physics pipeline.
    - For now, it provides the Firedrake-side PDE solve only.
    - A later wrapper can expose this solve to PyTorch through a custom autograd bridge
      or pyadjoint-based reduced functional workflow.
    """

    def __init__(
        self,
        mesh: fd.MeshGeometry,
        dt: float = 1e-2,
        T: float = 1.0,
        kappa: float = 1.0,
        degree: int = 1,
        dirichlet_bc_value: float = 0.0,
        solver_parameters: Optional[Dict[str, Any]] = None,
    ):
        self.degree = degree
        super().__init__(mesh=mesh, dt=dt,point_evaluator = None, solver_parameters=solver_parameters)
        self.mesh = mesh
        self.dt_value = dt
        self.T = T
        self.num_steps = int(round(T / dt))

        # Firedrake constants
        self.dt = fd.Constant(dt)
        self.kappa = fd.Constant(kappa)

        # Function space for state and forcing
        self.V = fd.FunctionSpace(self.mesh, "CG", self.degree)

        # Trial / Test / state containers
        self.u = fd.Function(self.V, name="u_next")
        self.u_prev = fd.Function(self.V, name="u_prev")
        self.f = fd.Function(self.V, name="forcing")
        self.v = fd.TestFunction(self.V)

        # Default homogeneous Dirichlet BC on the whole boundary
        self.bc = fd.DirichletBC(self.V, fd.Constant(dirichlet_bc_value), "on_boundary")

        # Solver parameters
        self.solver_parameters = solver_parameters or {
            "ksp_type": "preonly",
            "pc_type": "lu",
        }

    def residual(self) -> None:
        """
        Build the linear variational problem for one backward Euler step.

        Unknown: self.u
        Given:   self.u_prev, self.f
        """
        u_trial = fd.TrialFunction(self.V)
        v = self.v

        # Bilinear form
        self.a = (
            (1.0 / self.dt) * u_trial * v * fd.dx
            + self.kappa * fd.dot(fd.grad(u_trial), fd.grad(v)) * fd.dx
        )

        # Linear form
        self.L = (
            (1.0 / self.dt) * self.u_prev * v * fd.dx
            + self.f * v * fd.dx
        )

        return self.a - self.L

    def set_initial_condition(self, u0) -> None:
        """
        Set initial condition into self.u_prev.

        Parameters
        ----------
        u0 : float, Firedrake Expression, Firedrake Function, or callable-compatible expression
        """
        if isinstance(u0, fd.Function):
            self.u_prev.assign(u0)
        elif isinstance(u0, (int, float)):
            self.u_prev.assign(fd.Constant(u0))
        else:
            self.u_prev.interpolate(u0)

    def set_forcing(self, f_value) -> None:
        """
        Set forcing term into self.f.

        Parameters
        ----------
        f_value : float, Firedrake Expression, Firedrake Function
        """
        if isinstance(f_value, fd.Function):
            self.f.assign(f_value)
        elif isinstance(f_value, (int, float)):
            self.f.assign(fd.Constant(f_value))
        else:
            self.f.interpolate(f_value)

    def set_diffusivity(self, kappa_value: float) -> None:
        """
        Update scalar diffusivity.
        """
        self.kappa.assign(kappa_value)

    def update_dirichlet_bc(self, value: float) -> None:
        """
        Replace default homogeneous boundary condition by another constant value.
        """
        self.bc = fd.DirichletBC(self.V, fd.Constant(value), "on_boundary")
        self.residual()

    def compute_residual_norm(
        self,
        u_curr: fd.Function,
        u_prev: fd.Function,
        forcing: fd.Function,
    ) -> float:
        """
        Compute a simple norm-like quantity of the assembled residual action.

        Note:
        -----
        This is only a diagnostic placeholder.
        For training, we may later build a stronger PDE residual metric.
        """
        F = self.residual(u_curr, u_prev, forcing)
        assembled = fd.assemble(F)
        try:
            return float(np.linalg.norm(assembled.dat.data_ro))
        except Exception:
            return float(np.abs(assembled))
