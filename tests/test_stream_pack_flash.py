import sys
from types import SimpleNamespace

import pytest

from scripts import stream_pack_flash_oqh2 as pack


def test_fresh_flash_and_resume(tmp_path, monkeypatch):
    (tmp_path / "tokenizer.json").write_text("{}")
    disk = SimpleNamespace(free=109 * 1024**3)
    monkeypatch.setattr(pack.shutil, "disk_usage", lambda _: disk)
    with pytest.raises(OSError, match="110 GiB"):
        pack.prepare_output(tmp_path, pack.REPO_ID, True)
    assert not (tmp_path / ".hf_staging").exists()
    disk.free = 110 * 1024**3
    pack.prepare_output(tmp_path, pack.REPO_ID, True)
    disk.free = 30 * 1024**3
    pack.prepare_output(tmp_path, pack.REPO_ID, True)
    with pytest.raises(ValueError, match="differ"):
        pack.prepare_output(tmp_path, pack.REPO_ID, False)
    with pytest.raises(ValueError, match="differ"):
        pack.prepare_output(tmp_path, "other/checkpoint", True)


def test_flash_refuses_foreign_folders(tmp_path):
    expert = tmp_path / "packed_experts"
    expert.mkdir()
    (expert / "layer.bin").write_bytes(b"keep")
    with pytest.raises(ValueError, match="empty"):
        pack.prepare_output(tmp_path, pack.REPO_ID, True)
    assert (expert / "layer.bin").read_bytes() == b"keep"
    (tmp_path / ".hf_staging").symlink_to(expert)
    with pytest.raises(ValueError, match="symlinked"):
        pack.prepare_output(tmp_path, pack.REPO_ID, True)


def test_flash_download_pins_revision_and_preserves_cache(tmp_path, monkeypatch):
    cache = tmp_path / ".cache"
    cache.mkdir()
    (cache / "other").write_bytes(b"keep")
    dest = tmp_path / "config.json"

    def download(**kwargs):
        assert kwargs["revision"] == pack.FLASH_REVISION
        dest.write_text("{}")
        return str(dest)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert pack.hf_download_file(pack.REPO_ID, dest.name, dest) == dest
    assert (cache / "other").read_bytes() == b"keep"
