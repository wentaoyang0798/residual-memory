"""AdamW optimization of the memory and its interface."""

from dataclasses import dataclass

import torch

from .checkpoints import trainable
from .segments import SegmentRunner


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 5e-4
    address_lr_scale: float = 0.3
    mix_lr_scale: float = 80.0
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    full_step_targets: int = 100_000
    batch: int = 16
    segments: int = 32
    window: int = 256


class Trainer:
    def __init__(self, model, config=TrainConfig()):
        self.model, self.config = model, config
        self.runner = SegmentRunner(model, config.batch, config.window)
        named = trainable(model)
        self.parameters = list(named.values())
        address = named.pop("residual_memory.address.weight")
        mixture = named.pop("residual_memory.mix", None)
        groups = [
            dict(params=list(named.values()), lr_scale=1.0),
            dict(params=[address], lr_scale=config.address_lr_scale),
        ]
        if mixture is not None:
            # Keep fixed logits in the global clipping norm, with a zero optimizer step.
            scale = config.mix_lr_scale if model.residual_memory.config.mixture == "learned" else 0.0
            groups.append(dict(params=[mixture], lr_scale=scale))
        self.optimizer = torch.optim.AdamW(
            groups, lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.999), eps=1e-8
        )
        self.targets = self.updates = 0

    def learning_rate(self, packet_targets):
        return self.config.learning_rate * min(1.0, packet_targets / self.config.full_step_targets)

    def step(self, packet, weights=None, learning_rate=None, *, retrieval=None):
        """One update from a packet (``LaneBatcher.next``); a packet without targets only advances the memory.
        ``learning_rate`` replaces the schedule (QA post-training uses a fixed rate).
        ``retrieval`` selects targets for the additional distant-repeat loss."""
        device = self.runner.device
        batch = {k: packet[k].to(device) for k in ("inputs", "targets", "mask", "resets", "resets_after")}
        if packet["num_targets"] == 0:
            with torch.no_grad():
                for s in range(len(batch["inputs"])):
                    self.runner.segment(
                        batch["inputs"][s],
                        batch["mask"][s],
                        resets=batch["resets"][s],
                        resets_after=batch["resets_after"][s],
                    )
            return None
        if weights is not None:
            batch["weights"] = weights.to(device)
        if retrieval is not None:
            batch["retrieval"] = retrieval.to(device)
        rate = self.learning_rate(packet["num_targets"]) if learning_rate is None else learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = rate * group["lr_scale"]
        self.optimizer.zero_grad(set_to_none=True)
        trace = self.runner.replay_backward(batch)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.gradient_clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.targets += packet["num_targets"]
        self.updates += 1
        return dict(
            trace, learning_rate=rate, gradient_norm=float(norm), update=self.updates, total_targets=self.targets
        )

    def state_dict(self):
        return dict(
            optimizer=self.optimizer.state_dict(),
            targets=self.targets,
            updates=self.updates,
            memory_state={k: v.cpu() for k, v in self.runner.memory.state.items()},
            prefix={k: getattr(self.runner.prefix, k).cpu() for k in ("ids", "mask", "count")},
        )

    def load_state_dict(self, state):
        from .segments import RawPrefix

        device = self.runner.device
        self.optimizer.load_state_dict(state["optimizer"])
        self.targets, self.updates = state["targets"], state["updates"]
        self.runner.memory.state = {k: v.to(device) for k, v in state["memory_state"].items()}
        self.runner.prefix = RawPrefix(**{k: v.to(device) for k, v in state["prefix"].items()})
