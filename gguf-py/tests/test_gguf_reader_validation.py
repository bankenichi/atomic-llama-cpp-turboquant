import struct
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader


def _write_gguf(path, n_dims_field, dims, offset=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)


@pytest.mark.parametrize('raw, name', [(45, 'TQ3_1S'), (46, 'TQ4_1S')])
def test_legacy_tq_type_ids(tmp_path, raw, name):
    # this fork wrote TQ3_1S / TQ4_1S with the raw ids 45 / 46 before moving them to 243 / 244; the C++ loader maps them
    # (gguf_normalize_legacy_private_type in ggml/src/gguf.cpp) and so must the reader
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
    expected = GGMLQuantizationType[name]
    block_size, type_size = GGML_QUANT_SIZES[expected]
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    tname = b'legacy_tq'
    buf += struct.pack('<Q', len(tname)) + tname
    buf += struct.pack('<I', 1) + struct.pack('<Q', block_size)  # one block
    buf += struct.pack('<I', raw)
    buf += struct.pack('<Q', 0)  # tensor offset
    buf += b'\x00' * (-len(buf) % 32)  # default alignment
    buf += bytes(range(type_size))
    p = tmp_path / f'legacy_{name.lower()}.gguf'
    p.write_bytes(buf)
    reader = GGUFReader(p)
    assert reader.tensors[0].tensor_type == expected
    assert reader.tensors[0].n_bytes == type_size
