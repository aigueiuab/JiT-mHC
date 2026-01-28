"""
Manifold-Constrained Hyper-Connections (mHC) for JiT model
Based on: https://arxiv.org/abs/2512.24880
"""
import torch
import torch.nn as nn
from torch.nn import Module
import torch.nn.functional as F
from einops import rearrange, einsum, repeat


def sinkhorn_knopp(logits, num_iters=20, eps=1e-8):
    """
    Sinkhorn-Knopp algorithm for doubly stochastic matrix projection
    
    Args:
        logits: Input matrix (n, n)
        num_iters: Number of Sinkhorn iterations (default: 20 as per paper)
        eps: Small constant for numerical stability
    
    Returns:
        Doubly stochastic matrix (rows and columns sum to 1)
    """
    # First, make all elements positive via exp
    Z = torch.exp(logits)
    
    # Iteratively normalize rows and columns
    for _ in range(num_iters):
        # Normalize rows
        Z = Z / (Z.sum(dim=-1, keepdim=True) + eps)
        # Normalize columns
        Z = Z / (Z.sum(dim=-2, keepdim=True) + eps)
    
    return Z


class HyperConnectionsMHC(Module):
    """
    Manifold-Constrained Hyper-Connections for JiT Transformer blocks
    
    This replaces the standard residual connection with a learnable mapping
    that maintains stability through doubly stochastic constraints.
    
    Args:
        num_residual_streams: Number of parallel residual streams (n in paper)
        dim: Feature dimension
        branch: The transformer block (attention or MLP) to wrap
        layer_index: Layer index for initialization
        dropout: Dropout rate
        mhc_num_iters: Number of Sinkhorn-Knopp iterations (default: 20)
    """
    
    def __init__(
        self,
        num_residual_streams,
        *,
        dim,
        branch: Module | None = None,
        layer_index=None,
        dropout=0.0,
        mhc_num_iters=20,
    ):
        super().__init__()
        
        assert num_residual_streams > 0, "`num_residual_streams` must be greater than 0"
        
        self.branch = branch
        self.num_residual_streams = num_residual_streams
        self.dim = dim
        self.mhc_num_iters = mhc_num_iters
        
        # Initialize residual stream index
        init_residual_index = layer_index % num_residual_streams if layer_index is not None else 0
        
        # H_res: Residual mapping (n x n) - will be projected to doubly stochastic
        # Initialize with near-identity (diagonal dominant)
        init_h_res = torch.full((num_residual_streams, num_residual_streams), -8.0)
        init_h_res.fill_diagonal_(0.0)
        self.H_res_logits = nn.Parameter(init_h_res)
        
        # H_pre: Pre-mapping (1 x n) - weighted sum to create branch input
        # Initialize to select primarily from one stream
        init_h_pre = torch.full((1, num_residual_streams), -8.0)
        init_h_pre[:, init_residual_index] = 0.0
        self.H_pre_logits = nn.Parameter(init_h_pre)
        
        # H_post: Post-mapping (1 x n) - distribute branch output to streams
        # Initialize uniformly
        self.H_post_logits = nn.Parameter(torch.zeros(1, num_residual_streams))
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Layer norm for input
        self.norm = nn.LayerNorm(dim, eps=1e-6)
    
    def width_connection(self, residuals):
        """
        Width connection: aggregate from residual streams to branch input
        
        Args:
            residuals: (B*S, N, D) where S is num_streams
        
        Returns:
            branch_input: (B, N, D)
            residuals_out: (B*S, N, D) - updated residuals after H_res
            h_post: Post-mapping weights
        """
        streams = self.num_residual_streams
        B_total, N, D = residuals.shape
        B = B_total // streams
        
        # Reshape: (B*S, N, D) -> (B, S, N, D)
        residuals = rearrange(residuals, '(b s) n d -> b s n d', s=streams)
        
        # Apply H_res (doubly stochastic matrix) to update residual streams
        # H_res: (S, S) - each row is a convex combination
        h_res = sinkhorn_knopp(self.H_res_logits, num_iters=self.mhc_num_iters)
        
        # residuals_out = H_res @ residuals
        # (S, S) @ (B, S, N, D) -> (B, S, N, D)
        residuals_out = einsum(h_res, residuals, 's t, b t n d -> b s n d')
        
        # Apply H_pre to aggregate streams into branch input
        # H_pre: (1, S) with softmax (convex combination)
        h_pre = F.softmax(self.H_pre_logits, dim=-1)
        
        # branch_input = H_pre @ residuals
        # (1, S) @ (B, S, N, D) -> (B, 1, N, D) -> (B, N, D)
        branch_input = einsum(h_pre, residuals, 'v s, b s n d -> b v n d')
        branch_input = branch_input[:, 0, :, :]  # Remove the extra dimension
        
        # Apply layer norm to branch input
        branch_input = self.norm(branch_input)
        
        # H_post for depth connection
        h_post = F.softmax(self.H_post_logits, dim=-1)
        
        # Reshape residuals_out back: (B, S, N, D) -> (B*S, N, D)
        residuals_out = rearrange(residuals_out, 'b s n d -> (b s) n d')
        
        return branch_input, residuals_out, h_post
    
    def depth_connection(self, branch_output, residuals_out, h_post):
        """
        Depth connection: add branch output back to residual streams
        
        Args:
            branch_output: (B, N, D)
            residuals_out: (B*S, N, D)
            h_post: (1, S) - post-mapping weights
        
        Returns:
            output: (B*S, N, D)
        """
        streams = self.num_residual_streams
        B, N, D = branch_output.shape
        
        # Distribute branch output to streams using H_post
        # (B, N, D) @ (1, S) -> (B, S, N, D)
        distributed_output = einsum(branch_output, h_post, 'b n d, v s -> b s n d')
        distributed_output = rearrange(distributed_output, 'b s n d -> (b s) n d')
        
        # Add to residuals (residual connection)
        output = residuals_out + distributed_output
        
        return self.dropout(output)
    
    def forward(self, residuals, *branch_args, **branch_kwargs):
        """
        Forward pass through mHC
        
        Args:
            residuals: (B*S, N, D) - parallel residual streams
            *branch_args, **branch_kwargs: Arguments for branch module
        
        Returns:
            If branch is None: (branch_input, add_residual_fn)
            Otherwise: updated residuals
        """
        # Width connection
        branch_input, residuals_out, h_post = self.width_connection(residuals)
        
        def add_residual_fn(branch_output):
            return self.depth_connection(branch_output, residuals_out, h_post)
        
        if self.branch is None:
            return branch_input, add_residual_fn
        
        # Apply branch module
        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        
        # Depth connection
        return add_residual_fn(branch_output)


class ExpandStreams(Module):
    """Expand single stream to multiple parallel streams"""
    
    def __init__(self, num_streams):
        super().__init__()
        self.num_streams = num_streams
    
    def forward(self, x):
        """
        Args:
            x: (B, N, D)
        Returns:
            (B*S, N, D) - repeated S times
        """
        if self.num_streams == 1:
            return x
        # Use repeat to duplicate data across streams
        # x: (B, N, D) -> (B, S, N, D) -> (B*S, N, D)
        x = repeat(x, 'b n d -> b s n d', s=self.num_streams)
        x = rearrange(x, 'b s n d -> (b s) n d')
        return x.contiguous()


class ReduceStreams(Module):
    """Reduce multiple parallel streams to single stream via averaging"""
    
    def __init__(self, num_streams):
        super().__init__()
        self.num_streams = num_streams
    
    def forward(self, x):
        """
        Args:
            x: (B*S, N, D)
        Returns:
            (B, N, D) - averaged across streams
        """
        if self.num_streams == 1:
            return x
        # Reshape to (B, S, N, D) and average over streams
        x = rearrange(x, '(b s) n d -> b s n d', s=self.num_streams)
        x = x.mean(dim=1)  # Average over stream dimension
        return x


def create_mhc_wrapper(num_streams, dim, layer_index, dropout=0.0, mhc_num_iters=20):
    """
    Factory function to create mHC wrapper for transformer blocks
    
    Args:
        num_streams: Number of parallel residual streams
        dim: Feature dimension
        layer_index: Layer index for initialization
        dropout: Dropout rate
        mhc_num_iters: Number of Sinkhorn-Knopp iterations
    
    Returns:
        HyperConnectionsMHC instance
    """
    return HyperConnectionsMHC(
        num_streams,
        dim=dim,
        layer_index=layer_index,
        dropout=dropout,
        mhc_num_iters=mhc_num_iters
    )
