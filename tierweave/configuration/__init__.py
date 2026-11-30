"""Self-describing configuration and declared capabilities without runtime probes."""

from .models import (
    MISSING,
    EFFECT_DOMAINS,
    EFFECT_IMPACTS,
    ConstraintSpec,
    EffectSpec,
    OptionSpec,
    ValidationIssue,
    ValidationResult,
)
from .registry import ConfigRegistry
from .capabilities import CapabilityCatalog, CapabilitySpec, ValidationEvidence

__all__ = [
    "MISSING", "EFFECT_DOMAINS", "EFFECT_IMPACTS", "ConstraintSpec", "EffectSpec",
    "OptionSpec", "ValidationIssue", "ValidationResult", "ConfigRegistry",
    "CapabilityCatalog", "CapabilitySpec", "ValidationEvidence",
]
