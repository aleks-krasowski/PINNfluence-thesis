from typing import Callable, Iterable, Literal, Tuple

import deepxde as dde
import numpy as np
import torch


class PINNLoss(torch.nn.modules.loss._Loss):
    def __init__(
        self,
        reduction: str = "none",
        include_all_losses: bool = True,
        include_specific_ids: int = None,
        mode: Literal["mse", "l1", "l2"] = "mse",
        weights: Iterable[int] = None,
    ):
        """
        This class assumes that inputs come from the ModelWrapper class.
        ModelWrapper returns:
            for an input Tensor of shape [batch_size, n_args]
            a Tensor of shape [batch_size, n_loss_terms]
        where n_loss_terms depends on the number of individual loss terms with
        which it was initialized.
        I.e., number of PDEs + BCs + ICs

        This classes primary intention is its use with captums influence methods.

        Its specific use case to provide different losses for training and inference in
        data attribution methods by only forwarding individual loss terms for test samples,
        and keeping all of them for training samples.

        Args:
            reduction: which method of aggregation to use across batches.
                default: none (no reduction)
            include_all_losses: whether to include all loss terms in loss computation.
                Recommended for train samples.
                default: True
            include_specific_ids: list of specific loss terms to include in loss computation.
                IDs correspond to the column index outputted by the ModelWrapper class.
                Recommended for test samples.
                default: None
            mode: the type of loss to use, either "mse" (equivalent to "l2") or "l1".
                default: "mse"
        """
        super(PINNLoss, self).__init__()
        self.reduction = reduction
        self.include_all_losses = include_all_losses
        self.include_specific_ids = include_specific_ids
        self.mode = mode.lower()
        self.weights = torch.as_tensor(weights) if weights is not None else None

        if self.mode not in ["mse", "l2", "l1"]:
            raise ValueError("Mode must be either 'mse' or 'l1'.")

        assert include_all_losses != (
            include_specific_ids is not None
        ), "include_all_losses and include_specific_ids are mutually exlusive. Please either include all losses or specify individual IDs."

    def forward(self, input, target):
        # drop unneeded predictions
        if self.include_specific_ids is not None:
            input = input[:, self.include_specific_ids]

        losses = input
        if self.mode == "mse" or self.mode == "l2":
            losses = losses**2
        elif self.mode == "l1":
            losses = losses.abs()

        # losses = losses.sum(axis=1)
        if self.weights is not None:
            losses *= self.weights

        if self.reduction == "mean":
            return losses.mean()
        elif self.reduction == "none":
            return losses
        elif self.reduction == "sum":
            return losses.sum()
        else:
            raise NotImplementedError(f"Reduction {self.reduction} not implemented")


class ModelWrapper(torch.nn.Module):
    def __init__(
        self,
        net: torch.nn.Module,
        pde: Callable,
        bcs: Iterable[dde.icbc.BC] = None,
        include_pde: bool = True,
    ):
        super(ModelWrapper, self).__init__()
        self.net = net
        self.pde = pde
        self.bcs = bcs
        self.n_bcs = len(bcs) if bcs is not None else 0
        self.include_pde = include_pde
        self.default_float = dde.config.default_float()

        if self.bcs is not None:
            for bc in self.bcs:
                if isinstance(bc, dde.icbc.initial_conditions.IC):
                    bc.on_boundary = bc.on_initial

        assert (
            include_pde or bcs is not None
        ), "At least one of PDEs or BCs must be included."

        self.net.eval()

    def forward(self, x):
        self.net.zero_grad()

        if self.default_float == "float64" and not isinstance(x, torch.DoubleTensor):
            x = x.double()

        outputs = self.net(x)

        # Handle PDE outputs as list
        losses = []
        if self.include_pde:
            f = self.pde(x, outputs)
            if not isinstance(f, (list, tuple)):
                f = [f]
            losses.extend([fi.view(-1, 1) for fi in f])

        # Handle boundary conditions
        if self.bcs is not None:
            x_np = x.detach().cpu().numpy().astype(self.default_float)
            for i, bc in enumerate(self.bcs):
                bc_loss = torch.zeros((x.shape[0], 1), device=x.device)

                if not isinstance(bc, dde.icbc.PeriodicBC):
                    if isinstance(bc, dde.icbc.IC):
                        bc_mask = torch.tensor(
                            bc.on_initial(x_np, bc.geom.on_initial(x_np))
                        ).bool()
                    else:
                        bc_mask = torch.tensor(
                            bc.on_boundary(x_np, bc.geom.on_boundary(x_np))
                        ).bool()

                    if bc_mask.any():
                        x_subset = x[bc_mask].clone().detach().requires_grad_(True)
                        outputs_subset = self.net(x_subset)

                        # Usual handling
                        # NOTE:
                        # in NeumannBC and RobinBC
                        # the first argument (X) is incorrectly handled by deepxde if gradient is enabled
                        # make the following adjustments in deepxde/icbc/boundary_conditions.py
                        """
                        def normal_derivative(self, X, inputs, outputs, beg, end):
                            dydx = grad.jacobian(outputs, inputs, i=self.component, j=None)[beg:end]
                            if backend_name == 'pytorch' and X.requires_grad:
                                n = self.boundary_normal(X.clone().detach().numpy(), beg, end, None)
                            else:
                                n = self.boundary_normal(X, beg, end, None)
                            return bkd.sum(dydx * n, 1, keepdims=True)
                        """
                        # NOTE: there may be a cleaner solution - yet to be found:
                        bc_loss_curr = bc.error(
                            x_subset.detach().numpy(),
                            x_subset,
                            outputs_subset,
                            0,
                            bc_mask.sum(),
                        )
                        
                        bc_loss[bc_mask] = bc_loss_curr

                else:
                    bc_mask = torch.tensor(
                        bc.on_boundary(x_np, bc.geom.on_boundary(x_np))
                    ).bool()
                    
                    bc_points = bc.collocation_points(x_np)
                    bc_points_tensor = torch.tensor(bc_points, dtype=x.dtype, device=x.device, requires_grad=True)
                    bc_points_outputs = self.net(bc_points_tensor)

                    bc_loss_curr = bc.error(
                        bc_points_tensor.detach().numpy(),
                        bc_points_tensor,
                        bc_points_outputs,
                        0,
                        len(bc_points),
                    )

                    bc_loss[bc_mask] = bc_loss_curr

                losses.append(bc_loss)

        # Stack all losses
        total_loss = torch.cat(losses, dim=1)
        dde.grad.clear()
        return total_loss


class NetPredWrapper(torch.nn.Module):
    def __init__(
            self,
            net,
            pred_idx = None,
    ):
        super(NetPredWrapper, self).__init__()
        self.pred_idx = pred_idx
        self.net = net
        self.default_float = dde.config.default_float()

    def forward(self, x):
        if self.default_float == "float64" and not isinstance(x, torch.DoubleTensor):
            x = x.double()

        u = self.net(x) 

        if self.pred_idx is not None and u.shape[1] > 1:
            u = u[:, self.pred_idx]
        return u.view(-1, 1)



class ModifiedMLP(dde.nn.NN):
    """
    Modified MLP with gated mixing:
        u = act(W_u x_in + b_u)
        v = act(W_v x_in + b_v)
        for each hidden layer:
            x = act(W x + b)
            x = x * u + (1 - x) * v
        y = W_out x + b_out

    Args:
        layer_sizes: [in_dim, hidden_dim, ..., hidden_dim, out_dim].
                     All hidden dims must be equal (like the JAX impl).
        activation:  name or callable, e.g. "tanh" (single activation for all places).
        kernel_initializer: name understood by deepxde.initializers.get (e.g., "glorot_normal").
        regularization: optional, kept for API parity with FNN.
    """
    def __init__(self, layer_sizes, activation, kernel_initializer, regularization=None):
        super().__init__()

        if len(layer_sizes) < 3:
            raise ValueError("layer_sizes must be at least [in_dim, hidden_dim, out_dim].")

        hidden_dims = layer_sizes[1:-1]
        if len(set(hidden_dims)) != 1:
            raise ValueError("All hidden layers must have the same width for ModifiedMLP.")
        self.in_dim = layer_sizes[0]
        self.hidden_dim = hidden_dims[0]
        self.out_dim = layer_sizes[-1]
        self.num_layers = len(hidden_dims)

        # Activation: JAX version uses a single activation everywhere.
        if isinstance(activation, list):
            if len(activation) != 1:
                raise ValueError("ModifiedMLP expects a single activation function.")
            self.activation = dde.nn.activations.get(activation[0])
        else:
            self.activation = dde.nn.activations.get(activation)

        init_w = dde.nn.initializers.get(kernel_initializer)
        init_b = dde.nn.initializers.get("zeros")
        self.regularizer = regularization

        # Gating projections u, v : R^{in_dim} -> R^{hidden_dim}
        self.linear_u = torch.nn.Linear(self.in_dim, self.hidden_dim, dtype=dde.config.real(torch))
        self.linear_v = torch.nn.Linear(self.in_dim, self.hidden_dim, dtype=dde.config.real(torch))
        init_w(self.linear_u.weight); init_b(self.linear_u.bias)
        init_w(self.linear_v.weight); init_b(self.linear_v.bias)

        # Main hidden stack: first layer maps in_dim -> hidden_dim; the rest are hidden_dim -> hidden_dim
        self.linears = torch.nn.ModuleList()
        self.linears.append(torch.nn.Linear(self.in_dim, self.hidden_dim, dtype=dde.config.real(torch)))
        init_w(self.linears[-1].weight); init_b(self.linears[-1].bias)
        for _ in range(self.num_layers - 1):
            self.linears.append(torch.nn.Linear(self.hidden_dim, self.hidden_dim, dtype=dde.config.real(torch)))
            init_w(self.linears[-1].weight); init_b(self.linears[-1].bias)

        # Output layer: hidden_dim -> out_dim
        self.out_linear = torch.nn.Linear(self.hidden_dim, self.out_dim, dtype=dde.config.real(torch))
        init_w(self.out_linear.weight); init_b(self.out_linear.bias)

    def forward(self, inputs):
        x = inputs
        if self._input_transform is not None:
            x = self._input_transform(x)

        # Compute gates from the original (possibly transformed) input
        u = self.activation(self.linear_u(x))
        v = self.activation(self.linear_v(x))

        # Layer loop with gated mixing
        for linear in self.linears:
            x = self.activation(linear(x))
            x = x * u + (1.0 - x) * v

        # Final projection
        x = self.out_linear(x)

        if self._output_transform is not None:
            x = self._output_transform(inputs, x)
        return x