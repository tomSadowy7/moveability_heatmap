import torch


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None, indice_dict=None,
                 benchmark=False, permanent_thrust_allocator=False, enable_timer=False, **kwargs):
        self._features = features
        self.indices = indices                          # [N, 1 + ndim] int: (batch, x, y, z)
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = None
        self.int8_scale = None

    # As in spconv, `features` is a view of `_features` (VoMP assigns `_features` directly).
    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def dense(self, channels_first=True):
        """[B, C, *spatial] (channels_first) like spconv, from the sparse features."""
        f = self.features.reshape(self.features.shape[0], -1)
        out = torch.zeros((self.batch_size, *self.spatial_shape, f.shape[1]), dtype=f.dtype, device=f.device)
        idx = self.indices.long()
        out[tuple(idx[:, i] for i in range(idx.shape[1]))] = f
        return out.movedim(-1, 1).contiguous() if channels_first else out
