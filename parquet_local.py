"""Offline reader for ExeBench flat optional UTF8 columns (Parquet V1, Zstd)."""
import ctypes as c
import io
import struct

zstd = c.CDLL("libzstd.so.1")


def uint(f):
    value = 0
    for shift in range(0, 70, 7):
        b = f.read(1)[0]
        value |= (b & 127) << shift
        if b < 128:
            return value
    raise ValueError("varint")


def compact(f, kind=12):
    if kind in (1, 2):
        return kind == 1
    if kind in (4, 5, 6):
        n = uint(f)
        return (n >> 1) ^ -(n & 1)
    if kind == 8:
        return f.read(uint(f))
    if kind == 9:
        b = f.read(1)[0]
        return [compact(f, b & 15) for _ in range(uint(f) if b >= 240 else b >> 4)]
    if kind == 12:
        d, key = {}, 0
        while (b := f.read(1)[0]):
            key = key + (b >> 4) if b >= 16 else compact(f, 4)
            d[key] = compact(f, b & 15)
        return d
    raise ValueError(kind)


def footer(f):
    f.seek(-8, 2)
    length, magic = struct.unpack("<I4s", f.read(8))
    assert magic == b'PAR1'
    f.seek(-8-length, 2)
    return compact(f)


def runs(f, bits, count):
    out = []
    while len(out) < count:
        n = uint(f)
        if n & 1:
            for _ in range(n >> 1):
                v = int.from_bytes(f.read(bits), 'little')
                out.extend((v >> (bits*i)) & ((1 << bits)-1) for i in range(8))
        else:
            out.extend([int.from_bytes(f.read((bits+7)//8), 'little')] * (n >> 1))
    return out[:count]


def integer(f):
    return struct.unpack('<I', f.read(4))[0]


def column(f, meta):
    assert meta[4] == 6 and len(meta[3]) == 1
    f.seek(meta.get(11, meta[9]))
    left = meta[5]
    while left:
        page = compact(f)
        buf = c.create_string_buffer(page[2])
        assert zstd.ZSTD_decompress(buf, len(buf), f.read(page[3]), page[3]) == len(buf)
        data = io.BytesIO(buf.raw)

        def string():
            return data.read(integer(data)).decode()

        if page[1] == 2:
            table = [string() for _ in range(page[7][1])]
            continue
        assert page[1] == 0
        n, enc = page[5][1], page[5][2]
        left -= n
        valid = runs(io.BytesIO(data.read(integer(data))), 1, n)
        if enc == 8:
            indices = iter(runs(data, data.read(1)[0], sum(valid)))
        else:
            assert enc == 0
        for present in valid:
            yield (table[next(indices)] if enc == 8 else string()) if present else None


def read(path, names):
    with open(path, 'rb') as f:
        for group in footer(f)[4]:
            metas = {x[3][3][0].decode(): x[3] for x in group[1]}
            columns = [list(column(f, metas[name])) for name in names]
            assert all(len(col) == group[3] for col in columns)
            yield from zip(*columns)
