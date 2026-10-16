"""Checksum tests use authored bytes, not corpus records or transport stubs."""
import hashlib

import pytest

from delearn.data.fetch import import_file, validate_file
from delearn.repro import sha256

pytestmark = pytest.mark.unit


def metadata(path):
    return {"filesize": path.stat().st_size, "checksum": {"type": "MD5", "value": hashlib.md5(path.read_bytes()).hexdigest()}}


def test_import_verifies_before_and_after_copy(tmp_path):
    original = tmp_path / "authored.bin"
    original.write_bytes(b"handcrafted compressed-resource stand-in; integrity tests only")
    target = tmp_path / "copy.bin"
    import_file(original, target, metadata(original), sha256(original))
    assert target.read_bytes() == original.read_bytes()
    import_file(original, target, metadata(original), sha256(original))


@pytest.mark.parametrize("defect", ["sha256", "md5", "size"])
def test_bad_checksum_or_metadata_rejected(tmp_path, defect):
    original = tmp_path / "authored.bin"
    original.write_bytes(b"authored bytes")
    meta = metadata(original)
    expected = sha256(original)
    if defect == "sha256":
        expected = "0" * 64
    elif defect == "md5":
        meta["checksum"]["value"] = "0" * 32
    else:
        meta["filesize"] += 1
    with pytest.raises(ValueError):
        import_file(original, tmp_path / "must-not-exist.bin", meta, expected)
    assert not (tmp_path / "must-not-exist.bin").exists()
