"""Base training config for the real bimanual datasets of Interactive World Simulator, one HDF5 file per episode
(dataset type "mujoco", a historical name; loader lib/mujoco_dataset.py).

Every paper recipe overrides the image size, actions, epochs and batch sizes below."""

dataset_train = dict(
    seq_len=6,
    img_size=64,
)

dataset_val = dict(
    seq_len=6,
    img_size=64,
)

num_epoch = 200
val_num_epoch = 5

batch_size_train = 16
batch_size_val = 8

num_worker_train = 4
num_worker_val = 2

persistent_workers = True
prefetch_factor = 4
