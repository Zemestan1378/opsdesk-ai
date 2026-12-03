
import secrets
import time
from copy import deepcopy
from threading import Lock


class PendingTicketStore:
    """
    Temporarily stores ticket drafts awaiting user approval.

    Each draft receives a unique, single-use approval token.
    Drafts expire after 15 minutes.
    """

    def __init__(self, ttl_seconds: int = 900):
        self.ttl_seconds = ttl_seconds
        self._drafts = {}
        self._lock = Lock()

    def _remove_expired(self):
        """Remove expired drafts."""

        now = time.monotonic()

        expired_tokens = [
            token
            for token, item in self._drafts.items()
            if item["expires_at"] <= now
        ]

        for token in expired_tokens:
            del self._drafts[token]

    def create(self, draft: dict) -> str:
        """Store a draft and return its approval token."""

        if not isinstance(draft, dict):
            raise ValueError("Ticket draft must be a dictionary.")

        if not draft.get("title") or not draft.get("description"):
            raise ValueError(
                "Ticket title and description are required."
            )

        token = secrets.token_urlsafe(32)

        with self._lock:
            self._remove_expired()

            self._drafts[token] = {
                "draft": deepcopy(draft),
                "expires_at": time.monotonic() + self.ttl_seconds,
            }

        return token

    def consume(self, token: str) -> dict | None:
        """
        Retrieve and remove a draft.

        A token can only be consumed once.
        """

        if not token:
            return None

        with self._lock:
            self._remove_expired()

            item = self._drafts.pop(token, None)

            if item is None:
                return None

            return deepcopy(item["draft"])

    def discard(self, token: str) -> bool:
        """Cancel and remove a pending draft."""

        if not token:
            return False

        with self._lock:
            return self._drafts.pop(token, None) is not None


_pending_ticket_store = PendingTicketStore()


def get_pending_ticket_store() -> PendingTicketStore:
    return _pending_ticket_store
