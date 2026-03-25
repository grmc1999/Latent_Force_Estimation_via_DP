import firedrake as fd
import torch
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
import torch.nn as nn


class ForceEstimator(nn.Module):
    """
    Simple autoregressive force estimator.

    Input:
        u_prev  : previous PDE state
        f_prev  : previous forcing
        t_prev  : current time feature (optional scalar or embedding)

    Output:
        f_next
    """

    def __init__(
        self,
        num_dofs: int,
        hidden_dim: int = 128,
        use_time_input: bool = True,
    ):
        super().__init__()
        self.num_dofs = num_dofs
        self.use_time_input = use_time_input

        in_dim = 2 * num_dofs + (1 if use_time_input else 0)
        out_dim = num_dofs

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        u_prev: torch.Tensor,
        f_prev: torch.Tensor,
        t_prev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        u_prev : [B, num_dofs]
        f_prev : [B, num_dofs]
        t_prev : [B, 1] or None

        Returns
        -------
        f_next : [B, num_dofs]
        """
        inputs = [u_prev, f_prev]
        if self.use_time_input:
            if t_prev is None:
                raise ValueError("t_prev must be provided when use_time_input=True")
            inputs.append(t_prev)

        x = torch.cat(inputs, dim=-1)
        return self.net(x)