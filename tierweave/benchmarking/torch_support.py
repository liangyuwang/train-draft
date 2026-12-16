"""Compatibility imports for existing benchmark workloads."""

from .backends.torch import device_metadata, target_device, validate_device

__all__ = ["device_metadata", "target_device", "validate_device"]
