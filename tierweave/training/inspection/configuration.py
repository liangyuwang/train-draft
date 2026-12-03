"""Candidate validation and plan preview for the implemented training adapter."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Mapping

from ...compiler.preview import ExecutionPlanPreview
from ...configuration import ValidationIssue, ValidationResult
from ..policy.config import EngineConfig
from ..policy.options import get_training_registry
from .preview import TrainingDescription, compile_training_preview


@dataclass(frozen=True)
class CandidateValidation:
    """A versioned report distinguishing scalar validation from plan validation.

    ``valid`` means the supplied metadata and configuration compiled into a
    consistent plan. It never certifies tensor math, available memory, installed
    dependencies, device support, or measured speed. Without model context the
    result is ``needs_context`` even when all registered options are legal.
    """

    configuration: ValidationResult
    issues: tuple[ValidationIssue, ...]
    preview: ExecutionPlanPreview | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, ValidationResult):
            raise TypeError("configuration must be a ValidationResult")
        issues = tuple(self.issues)
        if any(not isinstance(issue, ValidationIssue) for issue in issues):
            raise TypeError("issues must contain ValidationIssue values")
        if self.preview is not None and not isinstance(self.preview, ExecutionPlanPreview):
            raise TypeError("preview must be an ExecutionPlanPreview or None")
        object.__setattr__(self, "issues", issues)

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    @property
    def status(self) -> str:
        if self.errors or not self.configuration.valid:
            return "invalid"
        return "valid" if self.preview is not None else "needs_context"

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    @property
    def effective_behavior(self) -> dict[str, Any]:
        if not self.configuration.valid:
            return {}
        values = self.configuration.resolved
        return {
            "global_statistics": values["engine.check_finite"] or values["engine.max_grad_norm"] is not None,
            "finite_acceptance": values["engine.check_finite"] or values["engine.max_grad_norm"] is not None,
            "gradient_clipping": values["engine.max_grad_norm"] is not None,
        }

    def to_dict(self, *, include_plan: bool = False) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "tierweave.training.candidate_validation",
            "status": self.status,
            "valid": self.valid,
            "configuration": self.configuration.to_dict(),
            "effective_behavior": self.effective_behavior,
            "issues": [asdict(issue) for issue in self.issues],
            "plan_id": self.preview.plan_id if self.preview is not None else None,
            "plan": self.preview.to_dict() if include_plan and self.preview is not None else None,
            "checks": {
                "registered_options": "passed" if self.configuration.valid else "failed",
                "static_plan": ("passed" if self.preview is not None else "failed"
                                if any(issue.code == "training_plan_rejected" for issue in self.errors) else "not_run"),
                "hardware_availability": "not_probed",
                "numerical_execution": "not_run",
                "performance": "not_measured",
            },
        }

    def to_json(self, *, include_plan: bool = False, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(include_plan=include_plan), sort_keys=True, indent=indent, allow_nan=False)


class InvalidCandidateError(ValueError):
    """A requested preview was rejected; ``validation`` contains structured reasons."""

    def __init__(self, validation: CandidateValidation) -> None:
        self.validation = validation
        details = "; ".join(issue.message for issue in validation.issues)
        super().__init__(details or f"Candidate status: {validation.status}")


def validate_training_candidate(
    candidate: Mapping[str, Any], *, description: TrainingDescription | None = None,
) -> CandidateValidation:
    """Resolve options and, with context, compile the real plan without running it.

    Scalar errors are accumulated by the registry. Context compilation reports
    the first rejected invariant with a stable issue code and its explanation.
    A configuration candidate never mutates the description or a live engine.
    """
    result = get_training_registry().validate(candidate)
    issues = list(result.issues)
    if not result.valid:
        return CandidateValidation(result, tuple(issues))
    if description is None:
        issues.append(ValidationIssue(
            None, "training_description_required",
            "Supply TrainingDescription to validate parameter placement, communication, dependencies and staging budgets.",
            severity="warning",
        ))
        return CandidateValidation(result, tuple(issues))
    if not isinstance(description, TrainingDescription):
        issues.append(ValidationIssue(None, "invalid_training_description", "description must be a TrainingDescription."))
        return CandidateValidation(result, tuple(issues))
    values = result.resolved
    config = EngineConfig(**{key.removeprefix("engine."): value for key, value in values.items() if key.startswith("engine.")})
    try:
        preview = compile_training_preview(description, config=config, max_pinned_bytes=values["runtime.max_pinned_bytes"])
    except (ValueError, TypeError) as error:
        issues.append(ValidationIssue(None, "training_plan_rejected", str(error)))
        return CandidateValidation(result, tuple(issues))
    return CandidateValidation(result, tuple(issues), preview)


def preview_training_candidate(
    candidate: Mapping[str, Any], *, description: TrainingDescription,
) -> ExecutionPlanPreview:
    """Return the validated inert plan, or raise with its structured rejection."""
    validation = validate_training_candidate(candidate, description=description)
    if not validation.valid or validation.preview is None:
        raise InvalidCandidateError(validation)
    return validation.preview
