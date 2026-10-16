"""Strict content-addressed resource record boundaries."""
import pytest
from pydantic import ValidationError

from delearn.repro import ResourceManifest


def authored_manifest():
    return dict(dataset="authored", upstream_release="1", downloaded_at="2026-01-01T00:00:00Z", urls=["https://example.com/resource"], sha256s=["a" * 64], byte_sizes=[10], license_id="authored-license", license_text_hash="b" * 64, attribution_policy="authored attribution", parser_sha256=None, row_counts={"raw": 1}, filtering_counts_by_reason={}, schema_map_hash=None, provenance={"kind": "handcrafted"})


def test_resource_manifest_roundtrip():
    manifest = ResourceManifest(**authored_manifest())
    assert ResourceManifest.model_validate_json(manifest.model_dump_json()) == manifest


@pytest.mark.parametrize("change", [{"sha256s": ["invalid"]}, {"byte_sizes": []}, {"byte_sizes": [-1]}, {"row_counts": {"raw": -1}}, {"unexpected": True}])
def test_resource_manifest_rejects_invalid_provenance(change):
    with pytest.raises(ValidationError):
        ResourceManifest(**{**authored_manifest(), **change})
