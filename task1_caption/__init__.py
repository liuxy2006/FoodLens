"""Food image captioning models."""

from .model_a import ResNet50GlobalEncoder, ResNet50GRUCaptioner

__all__ = ["ResNet50GlobalEncoder", "ResNet50GRUCaptioner"]
