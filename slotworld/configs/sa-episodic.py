"""Base training config for the manifest-backed HDF5 (air hockey) and LeWM datasets."""

dataset_train = dict(
    seq_len=10,
    img_size=128,
)

dataset_val = dict(
    seq_len=10,
    img_size=128,
)

num_epoch = 500
val_num_epoch = 5

batch_size_train = 16
batch_size_val = 16

num_worker_train = 4
num_worker_val = 2

persistent_workers = True
prefetch_factor = 4
