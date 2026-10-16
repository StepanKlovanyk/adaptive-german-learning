"""Authoritative dictionary/rule diagnosis; no LLM or analyzer dependency."""
from delearn.diagnosis.engine import diagnose, diagnose_text, validate_key
from delearn.diagnosis.keys import build_key
from delearn.diagnosis.resources import (EnumerationCertificate, FrozenLexicon, SlotLicense, SurfaceLookup)
from delearn.diagnosis.rules import ErrorRule, RuleBook, approved_rules

__all__ = ['diagnose', 'diagnose_text', 'validate_key', 'build_key', 'FrozenLexicon',
           'SurfaceLookup', 'SlotLicense', 'EnumerationCertificate', 'ErrorRule', 'RuleBook', 'approved_rules']
