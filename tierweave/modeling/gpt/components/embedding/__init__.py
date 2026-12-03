"""Embedding families and their public factories (slot: embedding).

Family index:
    learned.py  Learned token plus absolute-position embeddings.

See the family's index for position and input contracts.
"""

from .learned import learned_embedding

__all__ = ("learned_embedding",)
