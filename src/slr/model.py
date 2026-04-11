"""
src/slr/model.py
Sign Language Recognition model.
Architecture: Pose Encoder → Temporal Transformer → Classification head.

Input : (B, T, 543*3) keypoint sequences
Output: (B, n_classes) logits
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for sequences."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class KeypointEncoder(nn.Module):
    """
    Projects raw flattened keypoints into a learned embedding space.
    Optionally applies per-landmark group embeddings (body/face/hands).
    """

    def __init__(self, in_features: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)  # (B, T, d_model)


class SLRTransformer(nn.Module):
    """
    Sign Language Recognition via Temporal Transformer.

    Architecture:
        Keypoint MLP Encoder → Positional Encoding →
        Transformer Encoder (N layers) → CLS token pool → Linear classifier

    Args:
        n_keypoints   : total keypoints (543 for MediaPipe Holistic)
        n_coords      : 2 (xy) or 3 (xyz)
        n_classes     : number of sign classes
        d_model       : transformer hidden dim (256 recommended for Colab)
        n_heads       : attention heads
        n_layers      : transformer encoder layers
        max_seq_len   : max frame sequence length
        dropout       : dropout rate
    """

    def __init__(
        self,
        n_keypoints: int = 543,
        n_coords: int = 3,
        n_classes: int = 263,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dim_ff: int = 512,
        max_seq_len: int = 120,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_features = n_keypoints * n_coords

        # CLS token (learnable)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Input encoder
        self.encoder = KeypointEncoder(in_features, d_model, dropout)

        # Positional encoding
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len + 1, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN for training stability
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, T, n_keypoints * n_coords)
        Returns:
            logits : (B, n_classes)
        """
        B, T, _ = x.shape

        # Encode keypoints → (B, T, d_model)
        x = self.encoder(x)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        x = torch.cat([cls, x], dim=1)           # (B, T+1, d_model)

        # Positional encoding
        x = self.pos_enc(x)

        # Transformer
        x = self.transformer(x)  # (B, T+1, d_model)

        # Pool CLS token
        cls_out = x[:, 0]  # (B, d_model)

        # Classify
        return self.classifier(cls_out)  # (B, n_classes)

    def get_attention_weights(self, x: torch.Tensor):
        """For visualization: returns attention maps from first transformer layer."""
        B, T, _ = x.shape
        x = self.encoder(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_enc(x)

        # Hook into first layer
        attn_weights = []
        def hook(module, input, output):
            # output[1] is attention weights if need_weights=True
            pass

        return x  # placeholder — use captum or bertviz for full viz


class LightweightSLR(nn.Module):
    """
    Lighter version for edge deployment (mobile / Colab CPU).
    Uses LSTM instead of Transformer — faster, lower memory.
    """

    def __init__(
        self,
        n_keypoints: int = 543,
        n_coords: int = 3,
        n_classes: int = 263,
        hidden_size: int = 256,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        in_features = n_keypoints * n_coords

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True,
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        # Mean pool over time
        pooled = out.mean(dim=1)
        return self.classifier(pooled)


def build_model(config: dict) -> nn.Module:
    """Factory function — returns model from config dict."""
    arch = config.get("architecture", "transformer")

    if arch == "transformer":
        return SLRTransformer(
            n_keypoints=config.get("n_keypoints", 543),
            n_coords=config.get("n_coords", 3),
            n_classes=config["n_classes"],
            d_model=config.get("d_model", 256),
            n_heads=config.get("n_heads", 8),
            n_layers=config.get("n_layers", 4),
            dim_ff=config.get("dim_ff", 512),
            max_seq_len=config.get("max_seq_len", 120),
            dropout=config.get("dropout", 0.1),
        )
    elif arch == "lstm":
        return LightweightSLR(
            n_keypoints=config.get("n_keypoints", 543),
            n_coords=config.get("n_coords", 3),
            n_classes=config["n_classes"],
            hidden_size=config.get("hidden_size", 256),
            n_layers=config.get("n_layers", 2),
            dropout=config.get("dropout", 0.2),
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")


if __name__ == "__main__":
    # Quick sanity check
    print("Testing SLRTransformer...")
    model = SLRTransformer(n_classes=263)
    x = torch.randn(4, 120, 543 * 3)  # batch=4, T=120, features=1629
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    print("\nTesting LightweightSLR...")
    model_lite = LightweightSLR(n_classes=263)
    out_lite = model_lite(x)
    print(f"Output: {out_lite.shape}")
    print(f"Params: {sum(p.numel() for p in model_lite.parameters()):,}")
