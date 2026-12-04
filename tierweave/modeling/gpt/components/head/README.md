# Vocabulary head

This directory implements the `head` slot in the
[component registry](../README.md).

| File | Entry and responsibility |
| --- | --- |
| [linear.py](linear.py) | `linear_head`: bias-free projection from hidden states to vocabulary logits |
| [__init__.py](__init__.py) | Factory export |

The weight is independent of the token embedding table and declared as a
complete direct parameter. Forward returns logits; the caller owns loss and
sampling. A fused projection/loss implementation needs an explicit computation
and training boundary rather than silently changing this factory's output.

Read the registration for supported modes and precision combinations. See
[GPT composition](../../../../../docs/gpt.md) for model wiring and
[parameter layouts](../../../../../docs/parameter_layouts.md) for storage contracts.
