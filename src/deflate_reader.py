"""Read HDF5's single-filter DEFLATE chunks with libdeflate during indexing."""
import ctypes

import numpy as np


class DeflateReader:
    def __init__(self):
        library = ctypes.CDLL("libdeflate.so.0")
        library.libdeflate_alloc_decompressor.restype = ctypes.c_void_p
        self._decompress = library.libdeflate_zlib_decompress
        self._decompress.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                                     ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))
        self._free = library.libdeflate_free_decompressor
        self._free.argtypes = (ctypes.c_void_p,)
        self._decoder = library.libdeflate_alloc_decompressor()
        if not self._decoder:
            raise MemoryError("Could not allocate the DEFLATE decoder")
        self._last_chunk = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._free(self._decoder)
        self._last_chunk.clear()

    def __call__(self, dataset, start, end):
        start, end = int(start), int(end)
        props = dataset.id.get_create_plist()
        if (dataset.chunks is None or dataset.shape[0] != 1 or dataset.chunks[0] != 1
                or props.get_nfilters() != 1 or dataset.compression != "gzip"):
            return dataset[0, start:end]
        length = dataset.chunks[1]
        first = start // length * length
        last = (end - 1) // length * length
        values = np.empty(last + length - first, dtype=dataset.dtype)
        bytes_per_chunk = length * values.itemsize
        size = ctypes.c_size_t()
        cache = self._last_chunk.get(dataset.name)
        for block in range(first, last + 1, length):
            offset = block - first
            if cache is not None and cache[0] == block:
                values[offset:offset + length] = cache[1]
                continue
            mask, encoded = dataset.id.read_direct_chunk((0, block))
            if mask == 1:
                values[offset:offset + length] = np.frombuffer(encoded, dtype=values.dtype)
                continue
            address = values.ctypes.data + offset * values.itemsize
            status = self._decompress(self._decoder, encoded, len(encoded), address, bytes_per_chunk,
                                      ctypes.byref(size))
            if mask or status or size.value != bytes_per_chunk:
                raise ValueError(f"Could not decode {dataset.name} at sample {block}")
        self._last_chunk[dataset.name] = (last, values[-length:].copy())
        return values[start - first:end - first]
