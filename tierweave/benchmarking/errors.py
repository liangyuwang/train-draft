"""Preparation exclusions shared by workload and measurement adapters."""


class BenchmarkNotApplicable(Exception):
    """The owner determined during preparation that the case does not apply."""


class BenchmarkUnavailable(Exception):
    """The case applies but its required runtime or hardware is unavailable."""
