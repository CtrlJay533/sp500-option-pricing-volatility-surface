"""DLN layer implementations: Calibrators, Linear Embeddings, Ensemble of Lattices."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Calibrator(nn.Module):
    """1D piecewise-linear calibrator (1D lattice).
    
    Maps a scalar input from [a_min, a_max] to [0, 1] via piecewise-linear interpolation.
    Parameters are the K output values (b) at uniformly-spaced keypoints (a).
    
    For monotonic inputs, constraint: b[k] ≤ b[k+1] for all k.
    """

    def __init__(self, a_min=-100.0, a_max=100.0, num_keypoints=5, monotonic=True):
        """
        Args:
            a_min, a_max: input range
            num_keypoints: number of uniformly-spaced keypoints
            monotonic: if True, enforce b[k] ≤ b[k+1]
        """
        super().__init__()
        self.a_min = a_min
        self.a_max = a_max
        self.num_keypoints = num_keypoints
        self.monotonic = monotonic
        
        # Keypoints a are fixed
        self.register_buffer(
            'a',
            torch.linspace(a_min, a_max, num_keypoints)
        )
        
        # Parameters b ∈ [0, 1] are trained
        self.b = nn.Parameter(
            torch.linspace(0, 1, num_keypoints)
        )

    def forward(self, x):
        """Piecewise-linear interpolation.
        
        Args:
            x: scalar or batch of scalars
            
        Returns:
            interpolated output ∈ [0, 1]
        """
        # Clamp input to [a_min, a_max]
        x = torch.clamp(x, self.a_min, self.a_max)
        
        # Find surrounding keypoints
        # x is between a[i] and a[i+1]
        idx = torch.searchsorted(self.a, x, right=False)
        idx = torch.clamp(idx, 1, len(self.a) - 1)
        
        # Linear interpolation
        a_l = self.a[idx - 1]
        a_r = self.a[idx]
        b_l = self.b[idx - 1]
        b_r = self.b[idx]
        
        # Interpolation weight
        alpha = (x - a_l) / (a_r - a_l + 1e-8)
        alpha = torch.clamp(alpha, 0, 1)
        
        return b_l * (1 - alpha) + b_r * alpha

    def project_to_monotonic(self):
        """Enforce monotonicity by isotonic regression (pool adjacent violators)."""
        if not self.monotonic:
            return
        
        with torch.no_grad():
            b = self.b.data
            # Iteratively enforce the non-decreasing constraint. This is a simple
            # version of PAVA and is much better than sorting, which shuffles mapping.
            for i in range(1, len(b)):
                b[i] = torch.max(b[i], b[i-1])

class LinearEmbedding(nn.Module):
    """Linear embedding layer with separate matrices for monotonic and non-monotonic inputs.
    
    For monotonic inputs: W_m ≥ 0 (element-wise)
    For non-monotonic inputs: W_n unconstrained
    """

    def __init__(self, n_mono_in, n_nonmono_in, n_mono_out, n_nonmono_out):
        """
        Args:
            n_mono_in: number of monotonic inputs
            n_nonmono_in: number of non-monotonic inputs
            n_mono_out: number of outputs constrained to be monotonic
            n_nonmono_out: number of unconstrained outputs
        """
        super().__init__()
        self.n_mono_in = n_mono_in
        self.n_nonmono_in = n_nonmono_in
        self.n_mono_out = n_mono_out
        self.n_nonmono_out = n_nonmono_out
        
        # Monotonic embedding: W_m ≥ 0
        self.W_m = nn.Parameter(
            torch.randn(n_mono_out, n_mono_in) * 0.1 + 0.5
        )
        
        # Non-monotonic embedding
        self.W_n = nn.Parameter(
            torch.randn(n_nonmono_out, n_nonmono_in) * 0.1
        )
        
        # Bias
        self.bias = nn.Parameter(torch.zeros(n_mono_out + n_nonmono_out))

    def forward(self, x_mono, x_nonmono):
        """
        Args:
            x_mono: shape (..., n_mono_in)
            x_nonmono: shape (..., n_nonmono_in)
            
        Returns:
            output: shape (..., n_mono_out + n_nonmono_out)
        """
        out_mono = torch.matmul(x_mono, self.W_m.T)
        out_nonmono = torch.matmul(x_nonmono, self.W_n.T) if self.n_nonmono_in > 0 else torch.empty(*x_mono.shape[:-1], 0, device=x_mono.device)
        
        out = torch.cat([out_mono, out_nonmono], dim=-1)
        return out + self.bias

    def project_to_monotonic(self):
        """Enforce W_m ≥ 0 by clipping."""
        with torch.no_grad():
            self.W_m.data = torch.clamp(self.W_m.data, min=0)


class Lattice(nn.Module):
    """Multi-dimensional lattice with multilinear interpolation.
    
    Maps S inputs ∈ [0, 1]^S to a scalar output using piecewise multilinear interpolation.
    Has 2^S parameters (one for each vertex of the unit hypercube).
    """

    def __init__(self, num_inputs, monotonic_dims=None):
        """
        Args:
            num_inputs: S, dimension of input space
            monotonic_dims: list of input indices to enforce monotonicity on (e.g., [0, 1])
        """
        super().__init__()
        self.S = num_inputs
        self.monotonic_dims = monotonic_dims or []
        
        # Parameters: one per vertex of unit hypercube
        self.num_params = 2 ** num_inputs
        self.theta = nn.Parameter(torch.rand(self.num_params) * 0.1)

    def forward(self, x):
        """Multilinear interpolation.
        
        Args:
            x: shape (..., S), values in [0, 1]^S
            
        Returns:
            output: shape (...)
        """
        # Clamp to [0, 1]
        x = torch.clamp(x, 0, 1)
        
        # Compute interpolation weights for each vertex
        # psi[j] = product over dimensions d of either x[d] or (1 - x[d])
        batch_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.S)
        
        weights = []
        for j in range(self.num_params):
            # j in binary encodes which dimensions to select x[d] vs (1 - x[d])
            weight = torch.ones(x_flat.shape[0], device=x.device)
            for d in range(self.S):
                bit = (j >> d) & 1
                if bit == 1:
                    weight = weight * x_flat[:, d]
                else:
                    weight = weight * (1 - x_flat[:, d])
            weights.append(weight)
        
        # Stack weights: shape (num_params, batch_size)
        psi = torch.stack(weights, dim=0)
        
        # Output: psi^T theta
        output = torch.matmul(self.theta, psi)
        return output.reshape(*batch_shape)

    def project_to_monotonic(self):
        """Enforce monotonicity by constraining adjacent parameters.
        
        Simple version: for each monotonic dim, ensure theta is non-decreasing
        when stepping through that dimension.
        """
        if not self.monotonic_dims:
            return
        
        with torch.no_grad():
            theta = self.theta.data.clone()
            
            # For each monotonic dimension, enforce ordering
            for d in self.monotonic_dims:
                # Parameters differing only in dimension d should be ordered
                step = 2 ** d
                for start in range(0, self.num_params, 2 * step):
                    for i in range(step):
                        if start + i + step < self.num_params:
                            theta[start + i + step] = torch.max(
                                theta[start + i + step],
                                theta[start + i]
                            )
            
            self.theta.data = theta



class LatticeEnsemble(nn.Module):
    """Ensemble of G independent lattices.
    
    Each lattice takes S inputs and produces one output.
    Inputs are randomly permuted across lattices.
    """

    def __init__(self, num_lattices, inputs_per_lattice, monotonic_dims_per_lattice=None):
        """
        Args:
            num_lattices: G
            inputs_per_lattice: S
            monotonic_dims_per_lattice: list of list of monotonic dims per lattice
        """
        super().__init__()
        self.G = num_lattices
        self.S = inputs_per_lattice
        
        self.lattices = nn.ModuleList([
            Lattice(inputs_per_lattice, 
                   monotonic_dims=monotonic_dims_per_lattice[i] if monotonic_dims_per_lattice else None)
            for i in range(num_lattices)
        ])

    def forward(self, x):
        """
        Args:
            x: shape (..., G * S), concatenated inputs for all lattices
            
        Returns:
            output: shape (..., G)
        """
        batch_shape = x.shape[:-1]
        x_reshaped = x.reshape(-1, self.G, self.S)
        
        outputs = []
        for g, lattice in enumerate(self.lattices):
            out = lattice(x_reshaped[:, g, :])
            outputs.append(out)
        
        output = torch.stack(outputs, dim=-1)
        return output.reshape(*batch_shape, self.G)

    def project_to_monotonic(self):
        """Project all lattices to their monotonic constraints."""
        for lattice in self.lattices:
            lattice.project_to_monotonic()
