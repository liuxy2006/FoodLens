"""Model A: pretrained ResNet-50 global representation plus a GRU decoder."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

EncoderMode = Literal["frozen", "layer4", "all"]


class ResNet50GlobalEncoder(nn.Module):
    """ResNet-50 with its classifier replaced by an identity mapping."""

    output_dim = 2048

    def __init__(self, pretrained: bool = True, mode: EncoderMode = "frozen") -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = resnet50(weights=weights)
        self.backbone.fc = nn.Identity()
        self.mode: EncoderMode = "frozen"
        self.set_mode(mode)

    def set_mode(self, mode: EncoderMode) -> None:
        if mode not in {"frozen", "layer4", "all"}:
            raise ValueError("encoder mode must be frozen, layer4, or all")
        self.mode = mode
        for parameter in self.backbone.parameters():
            parameter.requires_grad = mode == "all"
        if mode == "layer4":
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()
        elif self.mode == "layer4":
            self.backbone.eval()
            self.backbone.layer4.train(mode)
        return self

    def forward(self, images: Tensor) -> Tensor:
        return self.backbone(images)


class ResNet50GRUCaptioner(nn.Module):
    """Global ResNet-50 representation conditioned GRU captioner."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.5,
        pretrained_encoder: bool = True,
        encoder_mode: EncoderMode = "frozen",
    ) -> None:
        super().__init__()
        if vocab_size <= 4:
            raise ValueError("vocab_size must include normal tokens in addition to specials")
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.encoder = ResNet50GlobalEncoder(pretrained_encoder, mode=encoder_mode)
        self.image_projection = nn.Linear(self.encoder.output_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
        self._reset_decoder_parameters()

    def _reset_decoder_parameters(self) -> None:
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[self.pad_id].zero_()
        nn.init.xavier_uniform_(self.image_projection.weight)
        nn.init.zeros_(self.image_projection.bias)
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def set_encoder_mode(self, mode: EncoderMode) -> None:
        self.encoder.set_mode(mode)

    def encode_images(self, images: Tensor) -> Tensor:
        features = self.encoder(images)
        initial_hidden = torch.tanh(self.image_projection(features))
        return initial_hidden.unsqueeze(0)

    def decode_step(self, token_ids: Tensor, hidden_state: Tensor) -> tuple[Tensor, Tensor]:
        """Return next-token logits and the updated GRU hidden state."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        embedded = self.embedding(token_ids)
        output, hidden_state = self.gru(embedded, hidden_state)
        logits = self.output_layer(self.dropout(output[:, -1]))
        return logits, hidden_state

    def forward(self, images: Tensor, captions: Tensor) -> dict[str, Tensor]:
        """Run Teacher Forcing with captions containing bos and eos tokens."""
        if captions.ndim != 2 or captions.size(1) < 2:
            raise ValueError("captions must have shape [batch, sequence>=2]")
        hidden = self.encode_images(images)
        decoder_inputs = captions[:, :-1]
        targets = captions[:, 1:]
        outputs, hidden = self.gru(self.embedding(decoder_inputs), hidden)
        logits = self.output_layer(self.dropout(outputs))
        return {"logits": logits, "targets": targets, "hidden_state": hidden}

    def loss(self, images: Tensor, captions: Tensor) -> Tensor:
        output = self(images, captions)
        return F.cross_entropy(
            output["logits"].reshape(-1, self.vocab_size),
            output["targets"].reshape(-1),
            ignore_index=self.pad_id,
        )

    @torch.no_grad()
    def generate(
        self,
        images: Tensor,
        bos_id: int,
        eos_id: int,
        max_length: int = 32,
    ) -> list[list[int]]:
        """Greedy autoregressive generation including bos and optional eos."""
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        was_training = self.training
        self.eval()
        hidden = self.encode_images(images)
        batch_size = images.size(0)
        current = torch.full((batch_size,), bos_id, dtype=torch.long, device=images.device)
        sequences = [[bos_id] for _ in range(batch_size)]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=images.device)
        for _ in range(max_length - 1):
            logits, hidden = self.decode_step(current, hidden)
            next_tokens = logits.argmax(dim=-1)
            for index, token in enumerate(next_tokens.tolist()):
                if not finished[index]:
                    sequences[index].append(token)
            finished |= next_tokens.eq(eos_id)
            if bool(finished.all()):
                break
            current = torch.where(finished, torch.full_like(next_tokens, self.pad_id), next_tokens)
        if was_training:
            self.train()
        return sequences
