"""Resource-bound analysis sets and explicit context/coverage licenses.

A lookup's enumeration guarantee concerns the whole scoped competitor set, not
whether an individual returned cell happens to have many morphology fields.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import (Constraint, Digest, FormCell, ID, Morph,
                                      SourceRef, Strict, require)
from delearn.repro import digest
from delearn.domain.normalization import DEFAULT_POLICY, NormalizationPolicy, normalize_answer


class SurfaceLookup(Strict):
    cells: list[FormCell]
    enumeration_status: Literal['enumerated', 'partial', 'unknown']
    coverage_certificate_sha256: Digest
    resource_manifest_sha256: Digest


class SlotLicense(Strict):
    """One joint construction tuple, never independent alternative value lists."""
    license_id: ID
    target_lemma_id: ID
    construction: str
    lookup_lemma_ids: list[ID]
    expected_morph: Morph
    context_sha256: Digest
    sources: list[SourceRef]
    # A sourced construction alternative can be grammatical yet task-incompatible.
    grammatical_alternative_cell_ids: list[ID] = Field(default_factory=list)


class EnumerationCertificate(Strict):
    scope_lemma_ids: list[ID]
    construction: str
    resource_manifest_sha256: Digest
    cells_sha256: Digest
    sources: list[SourceRef]
    rationale: str

    @model_validator(mode='after')
    def documented(self):
        require(bool(self.sources) and bool(self.rationale.strip()), 'Enumeration needs documented evidence')
        return self

    @property
    def sha256(self):
        return digest(self.model_dump(mode='json'))


class FrozenLexicon:
    """Pinned immutable-by-value cells, with optional reviewed coverage artifacts.

    Importing a partial dictionary never silently upgrades it to enumerated.
    Certificates bind the exact full cell inventory in their scope.
    """
    def __init__(self, cells: Iterable[FormCell], manifest_sha256: str, *,
                 licenses: Iterable[SlotLicense] = (),
                 enumeration: Iterable[EnumerationCertificate] = ()):
        require(isinstance(manifest_sha256, str) and len(manifest_sha256) == 64
                and all(c in '0123456789abcdef' for c in manifest_sha256), 'Invalid resource manifest digest')
        cells = [FormCell.model_validate_json(c.model_dump_json()) for c in cells]
        require(len({c.cell_id for c in cells}) == len(cells), 'Duplicate cell identity')
        self._cells = {c.cell_id: c for c in cells}
        self.manifest_sha256 = manifest_sha256
        license_list = list(licenses)
        require(len({c.license_id for c in license_list}) == len(license_list), 'Duplicate license identity')
        self._licenses = {c.license_id: SlotLicense.model_validate_json(c.model_dump_json()) for c in license_list}
        self._enumeration = [EnumerationCertificate.model_validate_json(c.model_dump_json()) for c in enumeration]
        for certificate in self._enumeration:
            require(certificate.resource_manifest_sha256 == manifest_sha256, 'Coverage resource mismatch')
            require(certificate.cells_sha256 == self.inventory_hash(certificate.scope_lemma_ids), 'Coverage inventory mismatch')

    def cell(self, cell_id: str) -> FormCell:
        # Do not hand mutable nested lists from the frozen inventory to callers.
        return FormCell.model_validate_json(self._cells[cell_id].model_dump_json())

    def cells(self, lemma_ids: list[str]) -> list[FormCell]:
        return [self.cell(cid) for cid, c in sorted(self._cells.items()) if c.lemma_id in lemma_ids]

    def inventory_hash(self, lemma_ids: list[str]) -> str:
        return digest([c.model_dump(mode='json') for c in self.cells(lemma_ids)])

    def lookup(self, surface: str, lemma_ids: list[str], construction: str,
               normalization: NormalizationPolicy = DEFAULT_POLICY) -> SurfaceLookup:
        relevant = [c for c in self._enumeration if set(c.scope_lemma_ids) == set(lemma_ids) and c.construction == construction]
        coverage = min(c.sha256 for c in relevant) if relevant else digest({
            'status': 'partial', 'scope': sorted(lemma_ids), 'construction': construction,
            'inventory': self.inventory_hash(lemma_ids), 'resource': self.manifest_sha256,
        })
        return SurfaceLookup(cells=[c for c in self.cells(lemma_ids) if normalize_answer(c.surface, normalization)[0] == surface],
                             enumeration_status='enumerated' if relevant else 'partial',
                             coverage_certificate_sha256=coverage,
                             resource_manifest_sha256=self.manifest_sha256)

    def case_candidates(self, surface: str, lemma_ids: list[str],
                        normalization: NormalizationPolicy = DEFAULT_POLICY) -> list[FormCell]:
        """Retrieve scoped case-only analyses, not a spelling/coverage license.

        The exact lookup contract remains unchanged. Callers may use these only
        for descriptive evidence and abstention, never affirmative/negative
        grading. Lowercasing deliberately does not conflate German ß with ss.
        """
        return [c for c in self.cells(lemma_ids)
                if normalize_answer(c.surface, normalization)[0].lower() == surface.lower()]

    def license(self, constraint: Constraint, context_sha256: str | None = None) -> SlotLicense:
        license_id = constraint.auxiliary_license_id or constraint.government_rule_id or constraint.constraint_id
        require(license_id in self._licenses, 'Missing joint slot license')
        license = self._licenses[license_id]
        require(bool(license.sources), 'Unsourced slot license')
        require(context_sha256 is None or license.context_sha256 == context_sha256, 'Slot license context changed')
        require(license.target_lemma_id == constraint.target_lemma_id and license.construction == constraint.construction
                and license.lookup_lemma_ids == constraint.lookup_lemma_ids, 'Slot license scope mismatch')
        # All known fields of the joint tuple are binding (also unassessed ones).
        require(license.expected_morph == constraint.expected_morph, 'Joint construction tuple mismatch')
        return SlotLicense.model_validate_json(license.model_dump_json())
