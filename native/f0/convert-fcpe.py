#!/usr/bin/env python3
"""torchfcpe 同梱の fcpe_c_v001.pt から重みだけを取り出して safetensors にする (torch は不要)。

使い方: python3 -I convert-fcpe.py <fcpe_c_v001.pt> <fcpe.safetensors>
入力は https://pypi.org/project/torchfcpe/0.0.4/ の wheel に入っている (MIT ライセンス)。
pickle は決めた型しか作れないようにして読むので、中のコードは実行されない。
"""
import collections
import io
import json
import pickle
import struct
import sys
import zipfile

source, target = sys.argv[1], sys.argv[2]
archive = zipfile.ZipFile(source)
pickle_name = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
root = pickle_name[: -len("data.pkl")]


def rebuild(storage, offset, size, stride, *unused):
    kind, key = storage
    contiguous = 1
    for length, step in zip(reversed(size), reversed(stride)):
        if length != 1 and step != contiguous:
            raise ValueError("連続していないテンソルには対応していません")
        contiguous *= length
    return kind, key, offset, tuple(size), contiguous


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"想定外の型です: {module}.{name}")

    def persistent_load(self, pid):
        return pid[1], pid[2]


model = Reader(io.BytesIO(archive.read(pickle_name))).load()["model"]
header, blobs, position = {}, [], 0
for name, (kind, key, offset, size, count) in model.items():
    if kind != "FloatStorage":
        raise ValueError(f"f32 ではありません: {name}")
    data = archive.read(f"{root}data/{key}")[offset * 4 : (offset + count) * 4]
    header[name] = {"dtype": "F32", "shape": list(size), "data_offsets": [position, position + len(data)]}
    blobs.append(data)
    position += len(data)
text = json.dumps(header).encode()
text += b" " * (-len(text) % 8)
with open(target, "wb") as out:
    out.write(struct.pack("<Q", len(text)))
    out.write(text)
    out.writelines(blobs)
print(f"{len(header)} tensors, {position} bytes")
