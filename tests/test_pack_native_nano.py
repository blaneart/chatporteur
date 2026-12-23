import json
import random

import pytest

from scripts import pack_native_nano as pack
from scripts.stream_pack_flash_oqh2 import PAGE_SIZE, write_aligned_safetensors

EXPERTS, HIDDEN, INPUT = 3, 64, 32
SHAPES = {"w1.weight": [HIDDEN, INPUT // 2], "w1.weight_scale": [HIDDEN, INPUT // 32],
          "w2.weight": [INPUT, HIDDEN // 2], "w2.weight_scale": [INPUT, HIDDEN // 32]}


@pytest.fixture
def checkpoints(tmp_path):
    rng = random.Random(1)
    native, mlx = tmp_path / "native", tmp_path / "mlx"
    native.mkdir(), mlx.mkdir()
    published, ours = {}, {}
    for a in ("layers.5", "layers.7", "mtp_layers.0"):
        for e in range(EXPERTS):
            for name, shape in SHAPES.items():
                published[f"{a}.experts.{e}.{name}"] = ("U8", shape, rng.randbytes(shape[0] * shape[1]))
    for a, b in ((5, 3), (7, 4)):
        for name, dtype, shape, size in (("gate.weight", "BF16", [EXPERTS, 8], 48), ("router_biases", "F32", [EXPERTS], 12)):
            data = rng.randbytes(size)
            published[f"layers.{a}.{name}"] = ours[f"language_model.model.layers.{b}.mlp.{name}"] = (dtype, shape, data)
        ours[f"language_model.model.layers.{b}.mlp.switch_mlp.w1.weight"] = ("U32", [EXPERTS, 1, 4], bytes(48))
    for segment, name, dtype, width in pack.SEGMENTS:
        rows, row = SHAPES[name]
        ours[f"language_model.mtp.layers.0.mlp.switch_mlp.{segment}"] = (
            "U32" if width == 4 else "U8", [EXPERTS, rows, row // width],
            b"".join(published[f"mtp_layers.0.experts.{e}.{name}"][2] for e in range(EXPERTS)))
    (mlx / "config.json").write_text("{}")

    def save():
        for folder, tensors in ((native, published), (mlx, ours)):
            write_aligned_safetensors(folder / "model.safetensors", [(n, *t) for n, t in tensors.items()])

    save()
    return native, mlx, tmp_path / "out", published, ours, save


def test_packs_the_published_bytes(checkpoints):
    native, mlx, out, published, ours, _ = checkpoints
    pack.build(native, mlx, out)
    layers = json.loads((out / "packed_experts/manifest.json").read_text())["layers"]
    assert sorted(layers) == ["3", "4"]
    for a, b in ((5, "3"), (7, "4")):
        layer = layers[b]
        data = (out / "packed_experts" / layer["file"]).read_bytes()
        assert len(data) == EXPERTS * layer["record_bytes"] and layer["record_bytes"] % PAGE_SIZE == 0
        assert (layer["input_dims"], layer["hidden_dims"], layer["mode"]) == (INPUT, HIDDEN, "mxfp4")
        for e in range(EXPERTS):
            for (_, name, _, _), s in zip(pack.SEGMENTS, layer["segments"]):
                at = e * layer["record_bytes"] + s["offset"]
                assert data[at : at + s["nbytes"]] == published[f"layers.{a}.experts.{e}.{name}"][2]
    kept = pack.Tensors(out)
    assert set(kept.info) == {n for n in ours if "model.layers" not in n or "switch_mlp" not in n}
    assert all(kept.bytes(n) == ours[n][2] for n in kept.info)


@pytest.mark.parametrize("name, message", [
    ("language_model.model.layers.4.mlp.gate.weight", "different routers"),
    ("language_model.mtp.layers.0.mlp.switch_mlp.w2.scales", "draft expert 0"),
])
def test_refuses_another_model(checkpoints, name, message):
    native, mlx, out, _, ours, save = checkpoints
    dtype, shape, data = ours[name]
    ours[name] = (dtype, shape, bytes([data[0] ^ 1]) + data[1:])
    save()
    with pytest.raises(ValueError, match=message):
        pack.build(native, mlx, out)
    assert not out.exists()


def test_leaves_other_folders_alone(checkpoints):
    native, mlx, out, *_ = checkpoints
    out.mkdir()
    (out / "keep").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        pack.build(native, mlx, out)
    assert [p.name for p in out.iterdir()] == ["keep"]
