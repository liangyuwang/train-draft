"""TierWeave shared framework. Public execution APIs live in their subpackages.

Importing this package exposes only core graph contracts. It does not import
training/model implementations, initialize distributed state, or load PyTorch.
"""

from .core.graph import Lane, Task, TaskContext, TaskGraph

__all__ = ["Lane", "Task", "TaskContext", "TaskGraph"]
