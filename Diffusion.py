import firedrake as fd
import torch
import numpy as np
from ML_Estimator import ForceEstimator
from PDE_Solver import LinearDiffusion
from Hybrid_Estimator import DifferentiableForceEstimator


if __name__ == "__main__":
    # Mesh
    mesh = fd.UnitSquareMesh(16, 16)

    # PDE solver
    pde = LinearDiffusion(
        mesh=mesh,
        dt=0.01,
        T=0.1,
        kappa=1.0,
        degree=1,
    )

    # Initial condition
    x, y = fd.SpatialCoordinate(mesh)
    u0 = fd.Function(pde.V, name="u0").interpolate(fd.sin(np.pi * x) * fd.sin(np.pi * y))

    # Known first force
    f0 = fd.Function(pde.V, name="f0").interpolate(x * (1.0 - x) * y * (1.0 - y))

    # DL force model
    num_dofs = pde.V.dim()
    force_model = ForceEstimator(
        num_dofs=num_dofs,
        hidden_dim=128,
        use_time_input=True,
    )

    # Hybrid system
    hybrid_model = DifferentiableForceEstimator(
        pde_solver=pde,
        force_model=force_model,
        device="cpu",
    )

    states, forces = hybrid_model(
        u0=u0,
        f0=f0,
        n_steps=5,
    )

    print(f"Generated {len(states)} states and {len(forces)} predicted forces.")