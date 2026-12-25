"""Portable sidecar weights. Only restart files include optimizer and live stream state."""

from dataclasses import asdict
from pathlib import Path

import torch

from .common import MODEL, REVISION
from .memory import MemoryConfig, attach_memory


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def save(path, model, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            backbone=MODEL,
            revision=REVISION,
            config=asdict(model.residual_memory.config),
            parameters={n: p.detach().cpu() for n, p in trainable(model).items()},
            **metadata,
        ),
        tmp,
    )
    tmp.replace(path)


def load(path, model, *, scales=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["backbone"], state["revision"]) != (MODEL, REVISION):
        raise ValueError("Backbone revision differs")
    config = MemoryConfig(**state.pop("config"))
    attach_memory(model, config, scales)
    live = trainable(model)
    saved = state.pop("parameters")
    if live.keys() != saved.keys():
        raise ValueError("Unexpected parameter names")
    with torch.no_grad():
        for name, param in live.items():
            value = saved[name]
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(name)
            param.copy_(value)
    return state
