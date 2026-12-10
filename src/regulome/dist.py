"""Multi-process training: one process per GPU, launched by torchrun.

    torchrun --nproc_per_node 4 -m regulome.cli train configs/train/k562.yaml --set train.strategy=ddp

Strategies (train.strategy):
    ddp   each GPU holds a full model copy and its own slice of every global batch. Gradients are
          averaged with all-reduce during the backward pass.
    fsdp  parameters, gradients and optimizer state are sharded across GPUs (FSDP2, fully_shard),
          and layers are all-gathered just in time. This is for models that don't fit on one GPU;
          on a small model it only adds communication, which is measured here rather than assumed.

Without torchrun (WORLD_SIZE unset) everything is a no-op, and training is single-process.
"""
from __future__ import annotations

import datetime
import os

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict


class Dist:
    def __init__(self, device: torch.device, distributed: bool = True):
        env = distributed and int(os.environ.get("WORLD_SIZE", 1)) > 1
        self.rank = int(os.environ.get("RANK", 0)) if env else 0
        self.world = int(os.environ.get("WORLD_SIZE", 1)) if env else 1
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0)) if env else 0
        self.enabled = self.world > 1
        self.device = device
        if self.enabled:
            if device.type == "cuda":
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device("cuda", self.local_rank)
                backend = "nccl"
            else:
                self.device = torch.device("cpu")          # MPS has no collective backend
                backend = "gloo"
            dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30),
                                    device_id=self.device if backend == "nccl" else None)

    @property
    def main(self) -> bool:
        return self.rank == 0

    def barrier(self):
        if self.enabled:
            dist.barrier()

    def all_reduce_sum(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        y = x.to(self.device)
        dist.all_reduce(y)
        return y.to(x.device)

    @torch.no_grad()
    def sync_buffers(self, model: torch.nn.Module) -> None:
        """Average floating-point buffers (BatchNorm running mean/var) across ranks.

        Each rank updates them from its own batches. Without this, ranks evaluate slightly different
        models and the checkpoint keeps only rank 0's statistics.
        """
        if not self.enabled:
            return
        for b in model.buffers():
            if b.is_floating_point():
                dist.all_reduce(b)
                b /= self.world

    def close(self):
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()


def wrap(model: torch.nn.Module, strategy: str, d: Dist) -> torch.nn.Module:
    if not d.enabled or strategy in (None, "none"):
        return model
    if strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        return DDP(model, device_ids=[d.local_rank] if d.device.type == "cuda" else None)
    if strategy == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        # explicit mesh: left to guess, FSDP picks the MPS accelerator on a Mac even for CPU training
        mesh = init_device_mesh(d.device.type, (d.world,))
        for block in [*model.tower, *model.trunk.layers]:      # one all-gather per block
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        return model
    raise ValueError(f"unknown strategy {strategy!r} (ddp, fsdp or none)")


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The module to call for evaluation: DDP's inner module (so no collective runs), FSDP itself."""
    return getattr(model, "module", model)


def _opts(d: Dist) -> StateDictOptions:
    return StateDictOptions(full_state_dict=True, cpu_offload=True) if d.enabled else StateDictOptions()


def full_state(model, opt, d: Dist):
    """Unsharded model and optimizer state (on rank 0). Collective: every rank must call it."""
    return get_state_dict(model, opt, options=_opts(d)) if opt is not None else \
        (get_state_dict(model, [], options=_opts(d))[0], None)


def load_full_state(model, opt, model_sd, optim_sd, d: Dist):
    set_state_dict(model, opt, model_state_dict=model_sd, optim_state_dict=optim_sd,
                   options=StateDictOptions(full_state_dict=True) if d.enabled else StateDictOptions())
