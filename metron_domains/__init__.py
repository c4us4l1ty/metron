"""Multi-domain scientific analysis modules for Metron.

Each domain converts scalar/series observations into the shared
evidence-linked domain result contract (schema_version 1). Domain modules are
deliberately separate from the shared observation/evidence infrastructure so
their scientific models can evolve independently.
"""

from .base import (
    DomainError,
    build_domain_result,
    validate_domain_result,
)
from .registry import OPERATIONS, analyze_domain, describe_domains

__all__ = [
    "DomainError",
    "OPERATIONS",
    "analyze_domain",
    "build_domain_result",
    "describe_domains",
    "validate_domain_result",
]
