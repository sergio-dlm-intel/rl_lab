"""Observations are a tensor or a dict of tensors (e.g. policy, goal, Shape context, masks), batched along dim 0."""

from collections.abc import Callable

import torch

Obs = torch.Tensor | dict[str, torch.Tensor]


def map_obs(fn: Callable[..., torch.Tensor], obs: Obs, *others: Obs) -> Obs:
    """Apply fn to the tensor, or to every entry of the dict; others are matched to obs entry by entry."""
    if isinstance(obs, dict):
        return {key: fn(value, *(other[key] for other in others)) for key, value in obs.items()}
    return fn(obs, *others)


def obs_tensors(obs: Obs) -> list[torch.Tensor]:
    return list(obs.values()) if isinstance(obs, dict) else [obs]
