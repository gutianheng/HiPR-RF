import os, zlib
from pathlib import Path
import h5py
import numpy as np
import sys
path = Path(sys.argv[1])
with h5py.File(path, 'r') as h:
    print('source_bytes', path.stat().st_size)
    size_hat = 0
    for k in ('RF0_I','RF0_Q','RF1_I','RF1_Q'):
        ds = h[k]
        print(k, ds.shape, ds.dtype, ds.compression, ds.chunks)
        n = int(np.prod(ds.shape))
        results = []
        for pos in np.linspace(0, n - 300000, 8, dtype=int):
            selector = tuple(slice(pos, pos+300000) if d==n else slice(None) for d in ds.shape)
            a = np.ascontiguousarray(ds[selector]).reshape(-1).view(np.uint64)
            keys, ix = np.unique(a, return_inverse=True)
            bits = max(1, (keys.size - 1).bit_length())
            planes = np.packbits((ix[:, None] >> np.arange(bits)) & 1, axis=0).T.copy()
            packed = zlib.compress(keys.tobytes(), 1) + zlib.compress(planes.tobytes(), 1)
            results.append(len(packed)/len(a))
            assert np.array_equal(keys[ix], a)
        size_hat += n * np.mean(results)
        print('sample_coded_bytes_per_scalar', np.min(results), np.mean(results), np.max(results))
    print('file_projected_coded_MiB', round(size_hat / 2**20, 2), 'measured_MAT_MiB', path.stat().st_size / 2**20, flush=True)
