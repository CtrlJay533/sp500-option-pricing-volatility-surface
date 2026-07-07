"""Deep Lattice Network (DLN) architecture."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .layers import Calibrator, LinearEmbedding, Lattice, LatticeEnsemble


def _estimate_dln_params(hidden_dim: int, num_lattices: int, lattice_dim: int) -> int:
    input_calibrators = 15 + 15
    linear_embed = 3 * hidden_dim
    mid_calibrators = 10 * hidden_dim
    lattice_params = num_lattices * (2 ** lattice_dim)
    output_layer = num_lattices + 1
    return input_calibrators + linear_embed + mid_calibrators + lattice_params + output_layer


def _evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    with torch.no_grad():
        for batch in loader:
            x_batch = batch[0].to(device)
            y_batch = batch[1].to(device)
            w_batch = batch[2].to(device) if len(batch) > 2 else torch.ones_like(y_batch)
            y_pred = model(x_batch).unsqueeze(-1)
            raw_loss = criterion(y_pred, y_batch)
            if raw_loss.dim() > 0:
                loss_sum += (raw_loss * w_batch.unsqueeze(-1)).sum().item()
            else:
                loss_sum += raw_loss.item() * x_batch.shape[0]
    return loss_sum / len(loader.dataset)


def choose_dln_capacity(num_quotes: int, lattice_dim: int = 2):
    hidden_dims = [8, 12, 16, 24, 32, 48, 64]
    num_lattices_options = [1, 2, 3, 4, 5, 6, 8]
    budget = max(num_quotes, 0)
    candidates = []
    for hidden_dim in hidden_dims:
        for num_lattices in num_lattices_options:
            params = _estimate_dln_params(hidden_dim, num_lattices, lattice_dim)
            if params <= budget:
                candidates.append((hidden_dim, num_lattices, params))
    if candidates:
        hidden_dim, num_lattices, _ = max(candidates, key=lambda x: (x[0], x[1]))
        return hidden_dim, num_lattices
    return hidden_dims[0], num_lattices_options[0]


class DeepLatticeNetwork(nn.Module):
    """Deep Lattice Network with alternating layers.
    
    Architecture: Calibrators → Linear Embedding → Calibrators → Ensemble of Lattices
    
    For options modelling:
    - Inputs: [log_moneyness, maturity_days]
    - Output: 1 scalar (normalized price or IV)
    """

    def __init__(
        self,
        hidden_dim=16,
        num_lattices=4,
        lattice_dim=3,
        monotonic_inputs=None,
        moneyness_range=(-1.0, 1.0),
        maturity_range=(0.0, 3.0),
        num_keypoints_in=15,
        num_keypoints_mid=10,
        output_min=0.03,
        output_max=1.50,
        verbose=False,
    ):
        """
        Args:
            hidden_dim: dimension of intermediate embeddings
            num_lattices: G, number of lattices in ensemble
            lattice_dim: S, number of inputs per lattice
            monotonic_inputs: list of input indices that should be monotonic
            output_min: minimum output value after final scaling
            output_max: maximum output value after final scaling
            verbose: print architecture info
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_lattices = num_lattices
        self.lattice_dim = lattice_dim
        self.monotonic_inputs = monotonic_inputs if monotonic_inputs is not None else [1]
        self.moneyness_range = tuple(moneyness_range)
        self.maturity_range = tuple(maturity_range)
        self.num_keypoints_in = int(num_keypoints_in)
        self.num_keypoints_mid = int(num_keypoints_mid)
        self.output_min = float(output_min)
        self.output_max = float(output_max)
        self.verbose = verbose

        # Input calibrators use the actual data range per-date when available.
        self.calibrator_in_moneyness = Calibrator(
            a_min=self.moneyness_range[0],
            a_max=self.moneyness_range[1],
            num_keypoints=self.num_keypoints_in,
            monotonic=(0 in self.monotonic_inputs),
        )
        self.calibrator_in_maturity = Calibrator(
            a_min=self.maturity_range[0],
            a_max=self.maturity_range[1],
            num_keypoints=self.num_keypoints_in,
            monotonic=(1 in self.monotonic_inputs),
        )

        # Linear embedding: choose monotonic vs non-monotonic inputs
        n_mono_in = int(0 in self.monotonic_inputs) + int(1 in self.monotonic_inputs)
        n_nonmono_in = 2 - n_mono_in
        if n_nonmono_in == 0:
            n_mono_out = hidden_dim
            n_nonmono_out = 0
        else:
            n_mono_out = hidden_dim // 2
            n_nonmono_out = hidden_dim - n_mono_out
        self.linear_embed = LinearEmbedding(
            n_mono_in=n_mono_in,
            n_nonmono_in=n_nonmono_in,
            n_mono_out=n_mono_out,
            n_nonmono_out=n_nonmono_out,
        )

        # Intermediate calibrators
        self.calibrators_mid = nn.ModuleList([
            Calibrator(
                a_min=0.0,
                a_max=1.0,
                num_keypoints=self.num_keypoints_mid,
                monotonic=(i < hidden_dim // 2),
            )
            for i in range(hidden_dim)
        ])

        # Ensemble of lattices
        self.lattice_ensemble = LatticeEnsemble(
            num_lattices=num_lattices,
            inputs_per_lattice=lattice_dim,
            monotonic_dims_per_lattice=[
                [0] if i == 0 else None
                for i in range(num_lattices)
            ],
        )

        self.n_mono_in = int(0 in self.monotonic_inputs) + int(1 in self.monotonic_inputs)
        self.n_nonmono_in = 2 - self.n_mono_in

        # Output layer (Lattices + Skips)
        self.output_linear = nn.Linear(num_lattices + self.n_mono_in + self.n_nonmono_in, 1)

        if verbose:
            mono_str = ",".join(str(i) for i in self.monotonic_inputs)
            print(f"[DLN] Architecture:")
            print(f"  Monotonic inputs: {mono_str}")
            print(f"  Linearly embedded outputs: {hidden_dim}")
            print(f"  Lattice ensemble: {num_lattices} lattices x {lattice_dim} inputs")
            print(f"  Input ranges: moneyness={self.moneyness_range}, maturity={self.maturity_range}")
            print(f"  Output range: [{self.output_min}, {self.output_max}]")

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x):
        """
        Args:
            x: shape (..., 2) with [log_moneyness, maturity_days]

        Returns:
            output: shape (...,), scaled to [output_min, output_max]
        """
        batch_shape = x.shape[:-1]
        x_flat = x.reshape(-1, 2)

        # Input calibration
        x_mono = []
        x_nonmono = []
        if 0 in self.monotonic_inputs:
            x_mono.append(self.calibrator_in_moneyness(x_flat[:, 0]))
        else:
            x_nonmono.append(self.calibrator_in_moneyness(x_flat[:, 0]))
        if 1 in self.monotonic_inputs:
            x_mono.append(self.calibrator_in_maturity(x_flat[:, 1]))
        else:
            x_nonmono.append(self.calibrator_in_maturity(x_flat[:, 1]))

        x_mono = torch.stack(x_mono, dim=-1) if x_mono else torch.empty(x_flat.shape[0], 0, device=x_flat.device)
        x_nonmono = torch.stack(x_nonmono, dim=-1) if x_nonmono else torch.empty(x_flat.shape[0], 0, device=x_flat.device)

        # Linear embedding
        x_embed = self.linear_embed(x_mono, x_nonmono)  # (..., hidden_dim)

        # Intermediate calibration
        x_cal = torch.stack([
            self.calibrators_mid[i](x_embed[:, i])
            for i in range(self.hidden_dim)
        ], dim=-1)  # (..., hidden_dim)

        # Ensure lattice ensemble input shape
        n_total = self.num_lattices * self.lattice_dim
        if self.hidden_dim != n_total:
            if self.hidden_dim > n_total:
                x_lattice = x_cal[:, :n_total]
            else:
                pad_size = n_total - self.hidden_dim
                x_lattice = torch.cat([
                    x_cal,
                    torch.zeros(x_cal.shape[0], pad_size, device=x_cal.device),
                ], dim=-1)
        else:
            x_lattice = x_cal

        # Lattice ensemble
        x_lattice_out = self.lattice_ensemble(x_lattice)  # (..., num_lattices)

        # Skip connections
        out_features = torch.cat([x_lattice_out, x_mono, x_nonmono], dim=-1)

        # Output layer
        logits = self.output_linear(out_features).squeeze(-1)
        output = torch.sigmoid(logits) * (self.output_max - self.output_min) + self.output_min
        return output.reshape(*batch_shape)

    def project_to_constraints(self):
        """Project parameters to satisfy monotonicity constraints."""
        self.calibrator_in_moneyness.project_to_monotonic()
        self.calibrator_in_maturity.project_to_monotonic()
        self.linear_embed.project_to_monotonic()
        for cal in self.calibrators_mid:
            cal.project_to_monotonic()
        self.lattice_ensemble.project_to_monotonic()
        
        # Ensure output linear layer weights remain positive for monotonicity
        num_mono_features = self.num_lattices + self.n_mono_in
        self.output_linear.weight.data[:, :num_mono_features].clamp_(min=0.0)
        
        if hasattr(self, 'calibrator_out') and self.calibrator_out is not None:
            self.calibrator_out.project_to_monotonic()
