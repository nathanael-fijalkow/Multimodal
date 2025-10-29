import torch
import torch.nn as nn
import math
from typing import Optional

class ImagePatchificationAndEmbedding(nn.Module):
    """Splits the image into patches and embeds them.
    
    Receives the transposed images of shape <batch_size, in_channels, img_size, img_size>.
    Creates patches of size patch_size with a total number of patches equal to
    num_patches=(img_size/patch_size)^2. Each patch is embedded into embed_dim.
    Results in a tensor of shape <batch_size, num_patches, embed_dim>.
    """
    
    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.in_channels = in_channels
        
        CONTINUE HERE

    def forward(self, transposed_image: torch.Tensor) -> torch.Tensor:
        x = transposed_image
        batch_size = x.shape[0]
        assert x.shape == (batch_size, self.in_channels, self.img_size, self.img_size)
        
        CONTINUE HERE 
               
        return x


def compute_position_embedding(sequence_length: int, embed_dim: int) -> torch.Tensor:
    """Compute sinusoidal position embeddings.
    
    Args:
        sequence_length: Length of the sequence
        embed_dim: Embedding dimension (must be divisible by 2)
    
    Returns:
        Position embedding tensor of shape (sequence_length, embed_dim)
    """
    assert embed_dim % 2 == 0, "embed_dim must be divisible by 2."
    
    position_embedding = torch.zeros(sequence_length, embed_dim)
    position = torch.arange(0, sequence_length, dtype=torch.float)
    position = torch.reshape(position, (sequence_length, 1))
    
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
    )
    div_term = torch.reshape(div_term, (1, embed_dim // 2))
    
    sin_terms = torch.sin(position * div_term)
    cos_terms = torch.cos(position * div_term)
    
    # All even terms are sin
    position_embedding[:, 0::2] = sin_terms
    # All odd terms are cos
    position_embedding[:, 1::2] = cos_terms
    
    return position_embedding


class ImageEmbedding(nn.Module):
    """Embeds image into token embeddings for Vision Transformer.
    
    Applies patch embedding, position embedding and optionally adds a class embedding.
    """
    
    def __init__(
        self,
        img_size: int,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
        add_cls_token: bool = True
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.add_cls_token = add_cls_token
        
        # Patch embedding
        self.patch_embedding = ImagePatchificationAndEmbedding(
            img_size, patch_size, in_channels, embed_dim
        )
        self.num_patches = self.patch_embedding.num_patches
        
        # Compute num tokens
        if add_cls_token:
            self.num_tokens = self.num_patches + 1
            self.class_emb_token = nn.Parameter(torch.zeros(1, embed_dim))
        else:
            self.num_tokens = self.num_patches
        
        # Position embedding
        self.position_embeding = compute_position_embedding(self.num_tokens, embed_dim)
        self.register_buffer('positional_embedding', self.position_embeding)
    
    def forward(self, transposed_image: torch.Tensor) -> torch.Tensor:
        batch_size = transposed_image.shape[0]
        
        # Compute patch embedding
        tokens_emb = self.patch_embedding(transposed_image)
        assert tokens_emb.shape == (batch_size, self.num_patches, self.embed_dim)
        
        if self.add_cls_token:
            # Add class embedding
            class_token_emb = self.class_emb_token.reshape((1, 1, self.embed_dim))
            class_token_emb = class_token_emb.expand(batch_size, -1, -1)
            tokens_emb = torch.cat((class_token_emb, tokens_emb), dim=1)
        
        assert tokens_emb.shape == (batch_size, self.num_tokens, self.embed_dim)
        
        # Add position embedding
        position_emb = self.position_embeding.reshape((1, self.num_tokens, self.embed_dim))
        tokens_emb += position_emb
        
        return tokens_emb


class MLP(nn.Module):
    """Multi-Layer Perceptron for the Transformer block."""
    
    def __init__(self, embed_dim: int, mlp_dim: int, dropout_rate: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention mechanism."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout_rate: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, embed_dim = x.shape
        
        # Generate Q, K, V matrices
        qkv = self.qkv_proj(x).reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch_size, num_heads, num_tokens, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled Dot-Product Attention
        attention_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = (attention_weights @ v).transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        output = self.out_proj(output)
        
        return output


class TransformerEncoderBlock(nn.Module):
    """Single Transformer Encoder Block."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer for image classification."""
    
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        mlp_dim: int = 512,
        dropout_rate: float = 0.1,
        add_cls_token: bool = True
    ):
        super().__init__()
        
        # Image embedding
        self.image_embedding = ImageEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            add_cls_token=add_cls_token
        )
        
        self.dropout = nn.Dropout(dropout_rate)
        
        # Transformer encoder
        self.transformer_encoder = nn.Sequential(
            *[TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout_rate) 
              for _ in range(num_layers)]
        )
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Embed images
        tokens_emb = self.image_embedding(x)
        out = self.dropout(tokens_emb)
        
        # Transformer encoder
        out = self.transformer_encoder(out)
        
        # Take the output of the class token for classification
        out = self.norm(out[:, 0])
        logits = self.head(out)
        
        return logits
