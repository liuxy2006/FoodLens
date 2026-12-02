import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size, pad_id, image_dim, max_length=48):
        super().__init__()

        hidden_size = 256
        self.pad_id = pad_id
        self.max_length = max_length

        self.image_projection = nn.Linear(image_dim, hidden_size)
        self.token_embedding = nn.Embedding(
            vocab_size,
            hidden_size,
            padding_idx=pad_id,
        )
        self.position_embedding = nn.Embedding(
            max_length,
            hidden_size,
        )

        layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer,
            num_layers=1,
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, image_features, token_ids):
        length = token_ids.size(1)

        if not 1 <= length <= self.max_length:
            raise ValueError("文本序列长度超出了位置编码范围")

        positions = torch.arange(
            length,
            device=token_ids.device,
        )
        text_features = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)
        )

        # 屏蔽当前位置之后的词元，避免训练时看到未来答案。
        causal_mask = torch.ones(
            length,
            length,
            dtype=torch.bool,
            device=token_ids.device,
        ).triu(1)

        decoded = self.decoder(
            tgt=text_features,
            memory=self.image_projection(image_features),
            tgt_mask=causal_mask,
            tgt_key_padding_mask=token_ids.eq(self.pad_id),
        )

        return self.output(decoded)


class ViTCaptionModel(nn.Module):
    def __init__(self, encoder, vocab_size, pad_id, max_length=48):
        super().__init__()

        self.pad_id = pad_id
        self.encoder = encoder.requires_grad_(False)
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            image_dim=encoder.config.hidden_size,
            max_length=max_length,
        )

    @classmethod
    def from_pretrained(
        cls,
        vocab_size,
        pad_id,
        max_length=48,
        model_name="google/vit-base-patch16-224",
    ):
        encoder = ViTModel.from_pretrained(
            model_name,
            add_pooling_layer=False,
        )

        return cls(
            encoder=encoder,
            vocab_size=vocab_size,
            pad_id=pad_id,
            max_length=max_length,
        )

    def train(self, mode=True):
        super().train(mode)

        # 当前实验冻结 ViT，解码器训练时编码器保持评估模式。
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode_images(self, pixel_values):
        self.encoder.eval()
        features = self.encoder(
            pixel_values=pixel_values
        ).last_hidden_state

        # 跳过 CLS token，保留图像块特征。
        return features[:, 1:, :]

    def forward(self, pixel_values, token_ids):
        image_features = self.encode_images(pixel_values)
        return self.decoder(image_features, token_ids)

    def loss(self, pixel_values, captions):
        if captions.size(1) < 2:
            raise ValueError("描述至少应包含 BOS 和一个预测目标")

        logits = self(pixel_values, captions[:, :-1])

        return F.cross_entropy(
            logits.transpose(1, 2),
            captions[:, 1:],
            ignore_index=self.pad_id,
        )

    def _next_log_probs(self, features, tokens, bos_id):
        logits = self.decoder(
            features,
            tokens,
        )[:, -1, :].clone()

        # 描述中间不生成 PAD 或新的 BOS。
        logits[:, self.pad_id] = -torch.inf
        logits[:, bos_id] = -torch.inf

        return F.log_softmax(logits, dim=-1)

    def _greedy(self, features, bos_id, eos_id, max_length):
        tokens = torch.full(
            (features.size(0), 1),
            bos_id,
            dtype=torch.long,
            device=features.device,
        )
        finished = torch.zeros(
            features.size(0),
            dtype=torch.bool,
            device=features.device,
        )

        for _ in range(max_length - 1):
            log_probs = self._next_log_probs(
                features,
                tokens,
                bos_id,
            )
            next_tokens = log_probs.argmax(dim=-1)

            # 已完成的样本使用 EOS 占位，最后统一裁剪。
            next_tokens = next_tokens.masked_fill(
                finished,
                eos_id,
            )
            tokens = torch.cat(
                (tokens, next_tokens[:, None]),
                dim=1,
            )
            finished |= next_tokens.eq(eos_id)

            if finished.all().item():
                break

        sequences = []

        for sequence in tokens.tolist():
            if eos_id in sequence:
                sequence = sequence[:sequence.index(eos_id) + 1]
            sequences.append(sequence)

        return sequences

    def _beam_one(
        self,
        features,
        bos_id,
        eos_id,
        max_length,
        beam_size,
        length_penalty,
    ):
        beams = [([bos_id], 0.0)]

        def rank(hypothesis):
            sequence, log_probability = hypothesis
            generated_length = max(len(sequence) - 1, 1)

            return log_probability / (
                generated_length ** length_penalty
            )

        for _ in range(max_length - 1):
            candidates = []

            for sequence, score in beams:
                # 已结束的候选保留原分数，不再追加词元。
                if sequence[-1] == eos_id:
                    candidates.append((sequence, score))
                    continue

                tokens = torch.tensor(
                    [sequence],
                    dtype=torch.long,
                    device=features.device,
                )
                log_probs = self._next_log_probs(
                    features,
                    tokens,
                    bos_id,
                )[0]

                # PAD、BOS 已被屏蔽，EOS 与普通词共同竞争。
                count = min(
                    beam_size,
                    log_probs.numel() - 2,
                )
                values, indices = log_probs.topk(count)

                for value, index in zip(
                    values.tolist(),
                    indices.tolist(),
                ):
                    candidates.append(
                        (sequence + [index], score + value)
                    )

            beams = sorted(
                candidates,
                key=rank,
                reverse=True,
            )[:beam_size]

            if all(
                sequence[-1] == eos_id
                for sequence, _ in beams
            ):
                break

        return max(beams, key=rank)[0]

    @torch.no_grad()
    def generate(
        self,
        pixel_values,
        bos_id,
        eos_id,
        max_length=48,
        strategy="greedy",
        beam_size=3,
        length_penalty=0.7,
    ):
        if not 2 <= max_length <= self.decoder.max_length:
            raise ValueError(
                "最大生成长度须在 2 与位置编码容量之间"
            )

        if strategy not in {"greedy", "beam"}:
            raise ValueError("解码策略必须是 greedy 或 beam")

        if beam_size < 1 or length_penalty < 0:
            raise ValueError(
                "Beam 宽度须为正数，长度惩罚须非负"
            )

        vocab_size = self.decoder.output.out_features

        if vocab_size < 4:
            raise ValueError("词表至少需要 4 个词元")

        if len({self.pad_id, bos_id, eos_id}) != 3:
            raise ValueError(
                "PAD、BOS 和 EOS 的编号须互不相同"
            )

        if not 0 <= bos_id < vocab_size:
            raise ValueError("BOS 编号超出词表范围")

        if not 0 <= eos_id < vocab_size:
            raise ValueError("EOS 编号超出词表范围")

        was_training = self.training
        self.eval()

        try:
            features = self.encode_images(pixel_values)

            if strategy == "greedy" or beam_size == 1:
                return self._greedy(
                    features,
                    bos_id,
                    eos_id,
                    max_length,
                )

            sequences = []

            for sample_features in features:
                sequence = self._beam_one(
                    features=sample_features.unsqueeze(0),
                    bos_id=bos_id,
                    eos_id=eos_id,
                    max_length=max_length,
                    beam_size=beam_size,
                    length_penalty=length_penalty,
                )
                sequences.append(sequence)

            return sequences

        finally:
            self.train(was_training)


def smoke_test():
    """使用随机小图检查训练和解码，无需下载预训练权重。"""
    torch.manual_seed(2026)

    config = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
    )
    encoder = ViTModel(
        config,
        add_pooling_layer=False,
    )

    model = ViTCaptionModel(
        encoder=encoder,
        vocab_size=100,
        pad_id=0,
        max_length=48,
    )

    images = torch.randn(2, 3, 32, 32)

    # 与 A 的词表规则一致，PAD=0、BOS=2、EOS=3。
    captions = torch.tensor(
        [
            [2, 10, 11, 3, 0],
            [2, 20, 3, 0, 0],
        ]
    )

    optimizer = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=1e-3,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    logits = model(images, captions[:, :-1])
    loss = model.loss(images, captions)

    assert logits.shape == (2, 4, 100)
    assert torch.isfinite(loss).item()

    loss.backward()

    assert model.decoder.image_projection.weight.grad is not None
    assert all(
        parameter.grad is None
        for parameter in model.encoder.parameters()
    )

    optimizer.step()

    print("输出形状", logits.shape)
    print(f"loss = {loss.item():.4f}")
    print("完成一次参数更新")

    for strategy in ("greedy", "beam"):
        sequences = model.generate(
            images,
            bos_id=2,
            eos_id=3,
            max_length=8,
            strategy=strategy,
        )

        assert len(sequences) == 2

        for sequence in sequences:
            assert sequence[0] == 2
            assert 2 <= len(sequence) <= 8
            assert 0 not in sequence
            assert 2 not in sequence[1:]
            assert 3 not in sequence[:-1]

        print(strategy, "解码通过", sequences)

    assert model.training
    assert not model.encoder.training

    print("模型测试全部通过")


if __name__ == "__main__":
    smoke_test()