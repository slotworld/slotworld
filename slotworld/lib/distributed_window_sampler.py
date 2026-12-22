"""Shard an epoch's reproducible replacement sample across DDP ranks."""
import torch
from torch.utils.data import Sampler


class DistributedWindowSampler(Sampler):
    def __init__(self, dataset, total_samples, num_replicas, rank, seed=42):
        if total_samples <= 0 or total_samples % num_replicas:
            raise ValueError('Global sample budget must be positive and divisible by world size')
        if not 0 <= rank < num_replicas:
            raise ValueError('Invalid rank')
        self.size = len(dataset)
        self.total_samples = total_samples
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total_samples // self.num_replicas

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randint(self.size, (self.total_samples,), generator=generator)
        return iter(indices[self.rank::self.num_replicas].tolist())
