"""Explicit implementation comparisons, measured costs and graph simulation."""

from .database import (
    MeasurementSource,
    ProfileBinding,
    ProfileDatabase,
    ProfileKey,
    ProfileStatistics,
    TensorSignature,
)
from .history import HistoryComparison, compare_reports
from .measurement import Measurement
from .metrics import Metric, metric_values, rank_metrics
from .errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .runner import (
    AccuracyCheck,
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkResult,
    PreparedBenchmark,
    compare_tensors,
    run_benchmark,
)
from .schema import BenchmarkDefinition, parse_manifest
from .report import format_report
from .registry import BenchmarkPoint, BenchmarkRegistry
from .discovery import (
    GroupBenchmark, ModuleBenchmark, PreparedModuleBenchmark, TensorBenchmark, get_benchmark, list_benchmarks,
    register_benchmarks,
)
from .projection import project_parameters, project_reference
from .suite import BenchmarkSuiteReport, run_manifest
from .simulation import (
    SimulatedSpan,
    Simulation,
    simulate,
)

__all__ = [
    "AccuracyCheck",
    "Measurement",
    "HistoryComparison",
    "compare_reports",
    "Metric",
    "metric_values",
    "rank_metrics",
    "BenchmarkCase",
    "BenchmarkDefinition",
    "BenchmarkPoint",
    "BenchmarkRegistry",
    "ModuleBenchmark",
    "PreparedModuleBenchmark",
    "TensorBenchmark",
    "GroupBenchmark",
    "get_benchmark",
    "list_benchmarks",
    "register_benchmarks",
    "project_parameters",
    "project_reference",
    "BenchmarkSuiteReport",
    "run_manifest",
    "parse_manifest",
    "format_report",
    "BenchmarkNotApplicable",
    "BenchmarkReport",
    "BenchmarkResult",
    "BenchmarkUnavailable",
    "PreparedBenchmark",
    "compare_tensors",
    "run_benchmark",
    "MeasurementSource",
    "ProfileBinding",
    "ProfileDatabase",
    "ProfileKey",
    "ProfileStatistics",
    "TensorSignature",
    "SimulatedSpan",
    "Simulation",
    "simulate",
]
