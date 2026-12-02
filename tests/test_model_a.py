import torch

from task1_caption.model_a import ResNet50GRUCaptioner


def test_model_a_forward_backward_and_greedy_generation():
    model = ResNet50GRUCaptioner(
        vocab_size=12,
        pad_id=0,
        embedding_dim=16,
        hidden_dim=32,
        dropout=0.1,
        pretrained_encoder=False,
        encoder_mode="frozen",
    )
    images = torch.randn(2, 3, 64, 64)
    captions = torch.tensor([[2, 4, 5, 3, 0], [2, 6, 3, 0, 0]])
    output = model(images, captions)
    assert output["logits"].shape == (2, 4, 12)
    loss = model.loss(images, captions)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.output_layer.weight.grad is not None
    sequences = model.generate(images, bos_id=2, eos_id=3, max_length=6)
    assert len(sequences) == 2
    assert all(sequence[0] == 2 and len(sequence) <= 6 for sequence in sequences)


def test_encoder_layer4_mode_only_unfreezes_layer4():
    model = ResNet50GRUCaptioner(
        vocab_size=8,
        pad_id=0,
        pretrained_encoder=False,
        encoder_mode="layer4",
    )
    assert any(parameter.requires_grad for parameter in model.encoder.backbone.layer4.parameters())
    assert not any(parameter.requires_grad for parameter in model.encoder.backbone.layer1.parameters())
