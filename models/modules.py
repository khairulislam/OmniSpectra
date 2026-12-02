import math
import numbers
from typing import Callable, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F


def softmax1(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    A variant of softmax that allows for zero attention.
    It adds a "null" or "garbage" logit of zero to the input tensor along the specified
    dimension before applying softmax. The probability corresponding to this null logit is
    then discarded. This allows the remaining attention weights to sum to a value less
    than 1, effectively letting the model "attend to nothing" if all other attention
    scores are sufficiently low (negative).
    """
    # Concatenate a zero logit.
    x = torch.cat([x, x.new_zeros(x.shape[:-1] + (1,))], dim=dim)
    # Compute softmax and discard the probability of the null logit.
    return x.softmax(dim=dim)[..., :-1]


class MLP(nn.Module):
    """A two-layer MLP.

    This uses a fully-connected layer to encode the input, then applies a non-linearity,
    then uses another fully-connected layer to decode back to the initial dimension, and
    finally applies (optional) dropout.

    :param in_features: size of input layer
    :param hidden_features: size of hidden layer
    :param activation: activation function to use after the expansion; default: GELU
    :param dropout: amount of dropout
    :param bias: whether to use bias in the layers
    """

    in_features: int
    hidden_features: int
    activation: Callable
    dropout: float
    bias: bool

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        activation: Optional[Callable] = None,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.activation = activation if activation is not None else nn.GELU()
        self.dropout = dropout
        self.bias = bias

        self.encoder = nn.Linear(in_features, hidden_features, bias=bias)
        self.decoder = nn.Linear(hidden_features, in_features, bias=bias)
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.activation(x)
        x = self.decoder(x)
        if self.dropout_layer is not None:
            x = self.dropout_layer(x)
        return x

def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    seq_len: int = None,
    pos: torch.Tensor = None,
    omega: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]
    device = q.device
    d = q.shape[-1]
    assert d % 2 == 0, "Embedding dimension must be even for RoPE."

    if pos is not None:
        # Continuous, physically anchored position (e.g. log-wavelength)
        # rather than integer sequence index. pos: (B, T), omega: (D//2,).
        # Rotating q/k by an object's own coordinate makes the attention
        # score a function of the *difference* in position between two
        # patches, which is invariant to any shift shared by both (e.g. a
        # per-object redshift), unlike the additive index-based scheme below.
        pos = pos.to(dtype=q.dtype)
        omega = omega.to(dtype=q.dtype)
        angles = pos.unsqueeze(-1) * omega               # (B, T, D//2)
        sin, cos = angles.sin().unsqueeze(1), angles.cos().unsqueeze(1)  # (B, 1, T, D//2)
    else:
        theta = 10000 ** (-torch.arange(0, d, 2, device=device).float() / d)
        idx = torch.arange(seq_len, device=device).float()
        sin, cos = torch.sin(idx[:, None] * theta), torch.cos(idx[:, None] * theta)
        # shape: [1, 1, T, D]
        sin, cos = sin[None, None, :, :], cos[None, None, :, :]

    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]

    q_rope = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
    k_rope = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)

    return q_rope, k_rope


class SelfAttention(nn.Module):
    """Collection of self-attention heads.

    :param embedding_dim: total dimensionality of the model (equal to
        `head_size * num_heads`)
    :param num_heads: number of heads
    :param bias: whether to include bias terms
    :param dropout: amount of dropout; used both for the attention and for the residual
        pathways
    :param causal: if true, use causal self-attention
    :param scale: if true, scale the scaled dot-product attention
    :param add_local_pos_embed: if true, add local position embedding
    """
    
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        causal: bool,
        dropout: float,
        bias: bool = True,
        scale: bool = False,
        add_local_pos_embed: bool = False,
        use_rope: bool = False,
        use_flash: bool = True
    ):
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim should be divisible by num_heads")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.causal = causal
        self.use_rope = use_rope

        if scale:
            self.scale = math.sqrt(embedding_dim // num_heads)
        else: self.scale = None
        self.enable_gqa = False
        self.add_local_pos_embed = add_local_pos_embed
        if add_local_pos_embed:
            head_dim = embedding_dim // num_heads
            self.get_v = nn.Conv1d(head_dim, head_dim, kernel_size=3, stride=1, padding=1,groups=head_dim)

        self.attention = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

        self.uses_flash = use_flash and hasattr(F, "scaled_dot_product_attention")
            
        if not self.uses_flash and self.causal:
            self.register_buffer("mask", torch.empty((1, 1, 0, 0), dtype=torch.bool))
        if not self.uses_flash:
            print('Flash attention not available !! Using vanilla attention instead.')
            
    def get_local_pos_embed(self, x):
        B, _, N, C = x.shape # batch size x number of heads x sequence length x embedding dimension
        W = N - 1 # minus class token
        x = x[:, :, 1:].transpose(-2, -1).contiguous().reshape(B * self.num_heads, -1, W)
        local_pe = self.get_v(x).reshape(B, -1, C, W).transpose(-2, -1).contiguous() # B, H, N-1, C
        local_pe = torch.cat((torch.zeros((B, self.num_heads, 1, C), device=x.device), local_pe), dim=2) # B, H, N, C
        return local_pe

    def apply_rope(self, q, k):
        """Applies RoPE to query and key tensors (B, H, T, D)."""
        B, H, T, D = q.shape
        # D must be even
        assert D % 2 == 0, "RoPE requires even dimension per head."
        half_d = D // 2

        # Rotary frequencies
        freq_seq = torch.arange(half_d, dtype=q.dtype, device=q.device)
        inv_freq = 1.0 / (10000 ** (freq_seq / half_d))  # shape: (half_d,)

        # Create sinusoidal angles
        pos = torch.arange(T, dtype=q.dtype, device=q.device)  # (T,)
        freqs = torch.einsum("t,d->td", pos, inv_freq)  # (T, half_d)

        sin, cos = freqs.sin(), freqs.cos()  # (T, half_d)
        sin, cos = sin[None, None, :, :], cos[None, None, :, :]  # (1, 1, T, half_d)

        # Split q and k
        q1, q2 = q[..., :half_d], q[..., half_d:]
        k1, k2 = k[..., :half_d], k[..., half_d:]

        # Apply rotation
        q_rotated = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
        k_rotated = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)

        return q_rotated, k_rotated

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, 
        return_attn: bool = False
    ) -> torch.Tensor:
        assert not (self.uses_flash and return_attn), "Flash attention doesn't support return_attn !! Use vanilla attention instead."

        B, T, C = x.shape
        q, k, v = self.attention(x).split(self.embedding_dim, dim=2)

        nh = self.num_heads
        hs = C // nh
        q = q.view(B, T, nh, hs).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)

        if self.use_rope:
            q, k = self.apply_rope(q, k)

        if self.uses_flash:
            dropout_p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=self.causal,
                scale=self.scale
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))  # (B, nh, T, T)

            if self.causal:
                if self.mask.shape[2] < T:
                    self.mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T) == 0
                att = att.masked_fill(self.mask[:, :, :T, :T], float('-inf'))

            if attn_mask is not None:
                if attn_mask.ndim == 2:  # (B, T)
                    attn_mask = attn_mask[:, None, None, :]  # (B, 1, 1, T)
                elif attn_mask.ndim == 3:  # (B, 1, T, T) or (B, T, T)
                    attn_mask = attn_mask.unsqueeze(1) if attn_mask.ndim == 3 else attn_mask
                
                # my attention mask already contains -inf, instead of 0/1
                # att = att.masked_fill(attn_mask == 0, float('-inf'))
                att = att + attn_mask  # Additive bias mask, already contains -inf

            att = F.softmax(att, dim=-1)
            att = self.attention_dropout(att)
            y = att @ v

        if self.add_local_pos_embed:
            local_pe = self.get_local_pos_embed(v)
            y = y + local_pe
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.residual_dropout(self.projection(y))
        
        if return_attn:
            return y, att
        return y

class TransformerBlock(nn.Module):
    """A transformer block, including layer norm, self-attention, another layer norm,
    and a two-layer MLP.

    :param embedding_dim: total dimensionality of the self-attention model (equal to
        `head_size * num_heads`)
    :param num_heads: number of self-attention heads
    :param bias: whether to include bias terms; used for layernorms, attention, and MLP
    :param dropout: amount of dropout; used for attention, resiudal pathway, and MLP
    :param causal: if true, use causal self-attention
    :param mlp_expansion: ratio between embedding dimension and side of MLP hidden layer
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        causal: bool,
        dropout: float,
        bias: bool = True,
        mlp_expansion: int = 4,
        scale: bool = False,
        add_local_pos_embed: bool = False,
        use_rope: bool = False,
        use_flash: bool = True
    ):
        super().__init__()

        self.layernorm1 = LayerNorm(embedding_dim, bias=bias)
        self.attention = SelfAttention(
            embedding_dim, num_heads, bias=bias, 
            dropout=dropout, causal=causal,
            scale=scale,
            add_local_pos_embed=add_local_pos_embed,
            use_rope=use_rope, use_flash=use_flash
        )
        self.layernorm2 = LayerNorm(embedding_dim, bias=bias)

        hidden_dim = mlp_expansion * embedding_dim
        self.mlp = MLP(embedding_dim, hidden_dim, nn.GELU(), dropout=dropout, bias=bias)

    def forward(self, x, attn_mask=None, return_attn=False):
        y = self.attention(self.layernorm1(x), attn_mask=attn_mask, return_attn=return_attn)
        if return_attn:
            y, att = y
        x = x + y
        x = x + self.mlp(self.layernorm2(x))
        
        if return_attn:
            return x, att
        return x


class LayerNorm(nn.Module):
    """Layer normalized with optional bias.

    This is based on PyTorch's :class:`~torch.nn.LayerNorm` module but is needed because
    PyTorch's version does not support disabling the bias.

    :param shape: shape of the input, following an arbitrary number of batch dimensions;
        that is, the input has dimensions `[d1, ..., dk, shape[0], ..., shape[-1]]`
    :param eps: value added to the denominator for numerical stability
    :param bias: whether to include a bias term
    :param dtype: data type to use for the parameters
    """

    normalized_shape: Tuple[int, ...]
    eps: float

    def __init__(
        self,
        shape: Union[int, Tuple[int, ...], torch.Size],
        eps: float = 1e-5,
        bias: bool = True,
        dtype=None,
    ):
        super().__init__()

        self.eps = eps
        if isinstance(shape, numbers.Integral):
            self.normalized_shape = (shape,)
        else:
            self.normalized_shape = tuple(shape)

        self.weight = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.empty(shape)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)

    def forward(self, input):
        return F.layer_norm(
            input, self.normalized_shape, self.weight, self.bias, self.eps
        )

def _init_by_depth(module: nn.Module, depth: int) -> None:
    """Initialize the weights of a module based on the depth of the model."""
    if isinstance(module, nn.Linear):
        fan_in = module.weight.size(-1)
        std = 1 / math.sqrt(2 * fan_in * depth)
        nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

# https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/naflexvit.py#L806
def create_attention_mask(
        patch_valid: torch.Tensor,
        num_prefix_tokens: int = 0,
        symmetric: bool = True,
        q_len: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Creates an attention mask from patch validity information.

    Supports two modes controlled by `symmetric`:
    1. `symmetric=True` (default): Creates a symmetric mask of shape
       [B, 1, seq_len, seq_len]. An attention pair (i, j) is allowed only if
       both token i and token j are valid. Suitable for standard self-attention.
    2. `symmetric=False`: Creates a potentially non-square mask of shape
       [B, 1, q_len, kv_len]. An attention pair (q, k) is allowed only if
       the key/value token k is valid. Query token validity is not checked
       in the mask itself. Useful for cross-attention or specific self-attention
       implementations `q_len` can be specified.

    Used for NaFlex mode to handle variable token counts and padding tokens.

    Args:
        patch_valid: Tensor of shape [B, N] with True for valid patches, False for padding.
        num_prefix_tokens: Number of prefix tokens (class token, register tokens)
            to prepend, which are always considered valid.
        symmetric: If True, create a symmetric mask.
            If False, create an expanded mask based only on key/value validity.
        q_len: Query sequence length override. Only used when `symmetric` is False.
            Defaults to the key/value sequence length (`kv_len`) if None.
        dtype: Dtype of the output attention mask (e.g., torch.float32).

    Returns:
        Attention mask tensor. Additive mask (-inf for masked, 0 for unmasked).
        Shape is [B, 1, seq_len, seq_len] if symmetric=True,
        or [B, 1, q_len, kv_len] if symmetric=False.
    """
    if patch_valid is None:
        return None

    patch_valid = patch_valid.bool() # Ensure boolean type
    B, N = patch_valid.shape
    kv_len = N # Initial key/value length is the number of patches

    # Prepend prefix tokens if any
    if num_prefix_tokens > 0:
        # Create prefix validity tensor on the same device/dtype base as patch_valid
        prefix_valid = patch_valid.new_ones((B, num_prefix_tokens), dtype=torch.bool)
        # Concatenate prefix and patch validity. Shape becomes [B, num_prefix_tokens + N]
        patch_valid = torch.cat([prefix_valid, patch_valid], dim=1)
        kv_len += num_prefix_tokens # Update total key/value sequence length

    if symmetric:
        # Symmetric mask is True where BOTH query and key are valid
        mask_bool = patch_valid.unsqueeze(-1) & patch_valid.unsqueeze(1)
        mask_bool = mask_bool.unsqueeze(1)  # Add head dimension: [B, 1, seq_len, seq_len]
    else:
        # Expanded mask
        q_len = q_len or kv_len
        mask_bool = patch_valid[:, None, None, :].expand(B, 1, q_len, kv_len)

    if dtype == torch.bool: return mask_bool
    
    # Create the float mask and apply masking using additive mask convention
    mask_float = torch.zeros_like(mask_bool, dtype=dtype)
    # Fill with negative infinity where mask_bool is False (masked positions)
    mask_float.masked_fill_(~mask_bool, torch.finfo(dtype).min)

    return mask_float


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
        bias=True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GatedMlp(nn.Module):
    """Implements SwiGLU and other gated feed-forward layers from Noam Shazeer's paper: https://arxiv.org/abs/2002.05202"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.SiLU,
        bias=True,
    ):
        super().__init__()
        out_features = out_features or in_features
        # If gated, multiply hidden_dim by 2/3 to account for extra matmul
        hidden_features = int(2 * (hidden_features or in_features) / 3)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=bias)

    def forward(self, x):
        x = self.fc2(self.act(self.fc1(x)) * self.fc3(x))
        return x

# class Attention(nn.Module):
#     def __init__(
#         self,
#         dim,
#         num_heads=8,
#         qkv_bias=False,
#         proj_bias=True,
#         attn_drop=0.0,
#         proj_drop=0.0,
#         allow_zero_attn=False,
#     ):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = head_dim**-0.5
#         self.allow_zero_attn = allow_zero_attn

#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim, bias=proj_bias)
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, x, mask=None):
#         B, N, C = x.shape
#         qkv = (
#             self.qkv(x)
#             .reshape(B, N, 3, self.num_heads, C // self.num_heads)
#             .permute(2, 0, 3, 1, 4)
#         )
#         q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

#         attn = (q @ k.transpose(-2, -1)) * self.scale

#         if mask is not None:
#             mask = mask.unsqueeze(1)  # Unsqueeze attention mask for multi-head
#             attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)

#         if self.allow_zero_attn:
#             attn = softmax1(attn)
#         else:
#             attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)

#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        use_rope=False,
        use_physics_attention=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.allow_zero_attn = allow_zero_attn
        self.use_rope = use_rope

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        if use_physics_attention:
            self.alpha_pos = nn.Parameter(torch.tensor(1.0))
            self.alpha_ivar = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, mask=None, ivar=None, rel_pos_bias=None, rope_pos=None, rope_omega=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        if self.use_rope:
            q, k = apply_rope(q, k, seq_len=N)
        elif rope_pos is not None:
            q, k = apply_rope(q, k, pos=rope_pos, omega=rope_omega)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if rel_pos_bias is not None and hasattr(self, 'alpha_pos'):
            attn = attn + self.alpha_pos * rel_pos_bias
            
        if ivar is not None and hasattr(self, 'alpha_ivar'):
            # BAYESIAN INFERENCE UPGRADE:
            ivar_i = ivar.unsqueeze(-1)
            ivar_j = ivar.unsqueeze(-2)
            combined = (ivar_i * ivar_j) / (ivar_i + ivar_j + 1e-6)
            ivar_bias = torch.log(combined + 1e-6)
            attn = attn + self.alpha_ivar * ivar_bias.unsqueeze(1)

        if mask is not None:
            # FIX 1 & 2: No unsqueeze needed, and use direct addition 
            # for the additive float mask generated by create_attention_mask
            attn = attn + mask

        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
            
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

# class CrossAttention(nn.Module):
#     def __init__(
#         self,
#         dim,
#         num_heads=8,
#         qkv_bias=False,
#         proj_bias=True,
#         attn_drop=0.0,
#         proj_drop=0.0,
#         allow_zero_attn=False,
#     ):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = head_dim**-0.5
#         self.allow_zero_attn = allow_zero_attn

#         self.q = nn.Linear(dim, dim, bias=qkv_bias)
#         self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim, bias=proj_bias)
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, x, context, mask=None):
#         B, N, C = x.shape
#         _, M, _ = context.shape

#         q = (
#             self.q(x)
#             .reshape(B, N, self.num_heads, C // self.num_heads)
#             .permute(0, 2, 1, 3)
#         )
#         kv = (
#             self.kv(context)
#             .reshape(B, M, 2, self.num_heads, C // self.num_heads)
#             .permute(2, 0, 3, 1, 4)
#         )
#         k, v = kv[0], kv[1]

#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         if mask is not None:
#             mask = rearrange(
#                 mask, "b n m -> b 1 n m"
#             )  # Unsqueeze / reshape for multi-head
#             attn = attn.masked_fill(mask, -torch.finfo(attn.dtype).max)

#         if self.allow_zero_attn:
#             attn = softmax1(attn)
#         else:
#             attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)

#         x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        use_physics_attention=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.allow_zero_attn = allow_zero_attn

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        if use_physics_attention:
            self.alpha_pos = nn.Parameter(torch.tensor(1.0))
            self.alpha_ivar = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, context, mask=None, q_ivar=None, k_ivar=None, rel_pos_bias=None):
        B, N, C = x.shape
        _, M, _ = context.shape

        q = (
            self.q(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        kv = (
            self.kv(context)
            .reshape(B, M, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if rel_pos_bias is not None and hasattr(self, 'alpha_pos'):
            attn = attn + self.alpha_pos * rel_pos_bias

        if q_ivar is not None and k_ivar is not None and hasattr(self, 'alpha_ivar'):
            # BAYESIAN INFERENCE UPGRADE:
            ivar_i = q_ivar.unsqueeze(-1)
            ivar_j = k_ivar.unsqueeze(-2)
            combined = (ivar_i * ivar_j) / (ivar_i + ivar_j + 1e-6)
            ivar_bias = torch.log(combined + 1e-6)
            attn = attn + self.alpha_ivar * ivar_bias.unsqueeze(1)
        
        if mask is not None:
            # FIX: create_attention_mask already outputs shape (B, 1, q_len, kv_len)
            # and contains float values (0.0 for valid, heavily negative for masked).
            # No rearrange or masked_fill is needed, just direct broadcasted addition.
            attn = attn + mask

        if self.allow_zero_attn:
            # Assuming softmax1 is defined elsewhere in your file
            attn = softmax1(attn) 
        else:
            attn = attn.softmax(dim=-1)
            
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class NormAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        norm_layer=nn.LayerNorm,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        use_rope=False,
        use_physics_attention=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.allow_zero_attn = allow_zero_attn
        self.use_rope = use_rope

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        self.q_norm = norm_layer(head_dim)
        self.k_norm = norm_layer(head_dim)
        if use_physics_attention:
            self.alpha_pos = nn.Parameter(torch.tensor(1.0))
            self.alpha_ivar = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, mask=None, ivar=None, rel_pos_bias=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.use_rope:
            q, k = apply_rope(q, k, seq_len=N)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if rel_pos_bias is not None and hasattr(self, 'alpha_pos'):
            attn = attn + self.alpha_pos * rel_pos_bias
        if ivar is not None and hasattr(self, 'alpha_ivar'):
            # BAYESIAN INFERENCE UPGRADE:
            ivar_i = ivar.unsqueeze(-1)
            ivar_j = ivar.unsqueeze(-2)
            combined = (ivar_i * ivar_j) / (ivar_i + ivar_j + 1e-6)
            ivar_bias = torch.log(combined + 1e-6)
            attn = attn + self.alpha_ivar * ivar_bias.unsqueeze(1)

        if mask is not None:
            attn = attn + mask

        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class NormCrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        proj_bias=True,
        norm_layer=nn.LayerNorm,
        attn_drop=0.0,
        proj_drop=0.0,
        allow_zero_attn=False,
        use_physics_attention=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.allow_zero_attn = allow_zero_attn

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        self.q_norm = norm_layer(head_dim)
        self.k_norm = norm_layer(head_dim)
        if use_physics_attention:
            self.alpha_pos = nn.Parameter(torch.tensor(1.0))
            self.alpha_ivar = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, context, mask=None, q_ivar=None, k_ivar=None, rel_pos_bias=None):
        B, N, C = x.shape
        _, M, _ = context.shape

        q = (
            self.q(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        kv = (
            self.kv(context)
            .reshape(B, M, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]

        q = self.q_norm(q)
        k = self.k_norm(k)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if rel_pos_bias is not None and hasattr(self, 'alpha_pos'):
            attn = attn + self.alpha_pos * rel_pos_bias
        if q_ivar is not None and k_ivar is not None and hasattr(self, 'alpha_ivar'):
            # BAYESIAN INFERENCE UPGRADE:
            ivar_i = q_ivar.unsqueeze(-1)
            ivar_j = k_ivar.unsqueeze(-2)
            combined = (ivar_i * ivar_j) / (ivar_i + ivar_j + 1e-6)
            ivar_bias = torch.log(combined + 1e-6)
            attn = attn + self.alpha_ivar * ivar_bias.unsqueeze(1)
            
        if mask is not None:
            attn = attn + mask

        if self.allow_zero_attn:
            attn = softmax1(attn)
        else:
            attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob) / keep_prob
        return x * random_tensor


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        mlp_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        gated_mlp=False,
        qk_norm=False,
        allow_zero_attn=False,
        use_rope=False,
        use_physics_attention=False,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)

        if not qk_norm:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                use_rope=use_rope,
                use_physics_attention=use_physics_attention,
            )
        else:
            self.attn = NormAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                norm_layer=norm_layer,
                attn_drop=attn_drop,
                proj_drop=drop,
                allow_zero_attn=allow_zero_attn,
                use_rope=use_rope,
                use_physics_attention=use_physics_attention,
            )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        if not gated_mlp:
            self.mlp = Mlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                bias=mlp_bias,
                drop=drop,
            )
        else:
            self.mlp = GatedMlp(
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                bias=mlp_bias,
            )

    def forward(self, x, attn_mask=None, ivar=None, rel_pos_bias=None, rope_pos=None, rope_omega=None):
        attn_kwargs = dict(mask=attn_mask, ivar=ivar, rel_pos_bias=rel_pos_bias)
        if rope_pos is not None:
            attn_kwargs["rope_pos"] = rope_pos
            attn_kwargs["rope_omega"] = rope_omega
        x = x + self.drop_path(self.attn(self.norm1(x), **attn_kwargs))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
