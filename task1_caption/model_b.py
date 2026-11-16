import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size, pad_id, image_dim, max_length=64):
        super().__init__()
        hidden_size = 256
        self.pad_id = pad_id
        self.image_projection = nn.Linear(image_dim, hidden_size)
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_length, hidden_size)

        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=512, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=1)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, image_features, token_ids):
        length = token_ids.size(1)
        positions = torch.arange(length, device=token_ids.device)
        text_features = self.token_embedding(token_ids) + self.position_embedding(positions)
        # 屏蔽描述中尚未生成的词元
        causal_mask = torch.ones(
            length, length, dtype=torch.bool, device=token_ids.device
        ).triu(1)
        decoded = self.decoder(
            tgt=text_features,
            memory=self.image_projection(image_features),
            tgt_mask=causal_mask,
            tgt_key_padding_mask=token_ids.eq(self.pad_id),
        )
        return self.output(decoded)


class ViTCaptionModel(nn.Module):
    def __init__(self, encoder, vocab_size, pad_id, max_length=64):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.decoder = CaptionDecoder(
            vocab_size, pad_id, image_dim=encoder.config.hidden_size, max_length=max_length
        )

    @torch.no_grad()
    def encode_images(self, pixel_values):
        self.encoder.eval()
        features = self.encoder(pixel_values=pixel_values).last_hidden_state
        return features[:, 1:, :]  # 跳过 CLS，保留图像块特征

    def forward(self, pixel_values, token_ids):
        image_features = self.encode_images(pixel_values)
        return self.decoder(image_features, token_ids)


if __name__ == "__main__":
    torch.manual_seed(42)
    config = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
    )
    vit = ViTModel(config, add_pooling_layer=False)
    pad_id = 0
    model = ViTCaptionModel(vit, vocab_size=100, pad_id=pad_id)
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=1e-3)

    images = torch.randn(2, 3, 32, 32)
    captions = torch.tensor([[1, 10, 11, 2, 0], [1, 20, 2, 0, 0]])

    optimizer.zero_grad()
    logits = model(images, captions[:, :-1])
    loss = F.cross_entropy(
        logits.transpose(1, 2), captions[:, 1:], ignore_index=pad_id
    )
    assert logits.shape == (2, 4, 100)
    assert torch.isfinite(loss).item()

    loss.backward()
    assert model.decoder.image_projection.weight.grad is not None
    optimizer.step()

    print("输出形状", logits.shape)
    print(f"loss = {loss.item():.4f}")
    print("完成一次参数更新")