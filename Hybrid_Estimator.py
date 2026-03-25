import firedrake as fd
import torch
from torch import nn
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from PDE_Solver import LinearDiffusion

class DifferentiableForceEstimator(nn.Module):
    """
    Hybrid autoregressive model:
    - predicts force with PyTorch
    - advances state with Firedrake PDE solver

    Current status
    --------------
    This is a structural skeleton.
    The PDE solve is not yet connected to autograd.
    """

    def __init__(
        self,
        pde_solver: LinearDiffusion,
        force_model: nn.Module,
        device: str = "cpu",
    ):
        super().__init__()
        self.pde_solver = pde_solver
        self.step_op = self.pde_solver.build_torch_step_operator()
        self.force_model = force_model
        self.device = device

    def forward(
        self,
        u0: fd.Function,
        f0: fd.Function,
        n_steps: int,
    ) -> Tuple[List[fd.Function], List[fd.Function]]:
        """
        Roll out predicted forcing and PDE states.

        Returns
        -------
        states : [u^1, ..., u^N]
        forces : [f^1, ..., f^N]
        """
        states = []
        forces = []

        u_prev_t = fd.ml.pytorch.to_torch(u0.copy(deepcopy=True)).unsqueeze(0).to(self.device)
        f_prev_t = fd.ml.pytorch.to_torch(f0.copy(deepcopy=True)).unsqueeze(0).to(self.device)

        for step in range(n_steps):

            t_prev_t = torch.tensor(
                [[step * float(self.pde_solver.dt_value)]],
                dtype=torch.float32,
                device=self.device,
            )

            # Predict next force
            f_next_t = self.force_model(u_prev_t, f_prev_t, t_prev_t)

            # PDE solve
            u_next_t = self.pde_solver.step_op(
                u_prev=u_prev_t,
                forcing=f_next_t,
            )

            states.append(u_next_t.copy(deepcopy=True))
            forces.append(f_next_t.copy(deepcopy=True))

            u_prev_t = u_next_t
            f_prev_t = f_next_t

        return states, forces