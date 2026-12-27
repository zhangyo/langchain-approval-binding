"""Digest of a tool call: SHA-256 over domain-tagged RFC 8785 canonical JSON."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import rfc8785

DIGEST_ALG = "sha256"
CANON = "langchain-approval-binding/action/v1+jcs-rfc8785"
_DOMAIN_TAG = b"langchain-approval-binding/action/v1\x00"


class CanonicalizationError(ValueError):
    """The arguments have no unambiguous canonical JSON form, so they can't be bound."""


def action_digest(name: str, args: Mapping[str, Any]) -> str:
    """Return the hex digest of a tool name and its arguments.

    The digest is ``SHA-256(tag || JCS({"args": args, "name": name}))``, where ``tag``
    is ``langchain-approval-binding/action/v1`` followed by a NUL byte. Any language
    with an RFC 8785 library can recompute it.

    Numbers follow JSON rules, so ``20`` and ``20.0`` are the same value, and integers
    beyond 2**53 are refused. Pass money as a string of minor units ("2000").

    Raises:
        CanonicalizationError: If the arguments aren't plain, finite JSON.
    """
    try:
        body = rfc8785.dumps({"args": dict(args), "name": name})
    except (rfc8785.CanonicalizationError, TypeError, ValueError, RecursionError) as exc:
        msg = f"Arguments of tool {name!r} can't be bound to an approval: {exc}"
        raise CanonicalizationError(msg) from exc
    return hashlib.sha256(_DOMAIN_TAG + body).hexdigest()
