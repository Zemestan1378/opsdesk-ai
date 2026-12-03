
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Ticket


ALLOWED_PRIORITIES = {
    "low",
    "medium",
    "high",
    "critical",
}

ALLOWED_STATUSES = {
    "open",
    "in_progress",
    "resolved",
    "closed",
}


def create_ticket(
    db: Session,
    title: str,
    description: str,
    category: str = "general",
    priority: str = "medium",
    requester_name: str | None = None,
) -> Ticket:
    """Create and persist a new support ticket."""

    title = title.strip()
    description = description.strip()

    if not title:
        raise ValueError("Ticket title cannot be empty.")

    if not description:
        raise ValueError("Ticket description cannot be empty.")

    if len(title) > 200:
        raise ValueError("Ticket title cannot exceed 200 characters.")

    if priority not in ALLOWED_PRIORITIES:
        raise ValueError("Invalid ticket priority.")

    ticket = Ticket(
        title=title,
        description=description,
        category=category.strip() or "general",
        priority=priority,
        status="open",
        requester_name=(
            requester_name.strip()
            if requester_name and requester_name.strip()
            else None
        ),
    )

    try:
        db.add(ticket)
        db.commit()
        db.refresh(ticket)

        return ticket

    except Exception:
        db.rollback()
        raise


def get_ticket(
    db: Session,
    ticket_id: int,
) -> Ticket | None:
    """Retrieve a ticket by its ID."""

    return db.get(Ticket, ticket_id)


def list_tickets(
    db: Session,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Ticket]:
    """Retrieve tickets with optional status filtering."""

    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    statement = select(Ticket)

    if status is not None:
        if status not in ALLOWED_STATUSES:
            raise ValueError("Invalid ticket status.")

        statement = statement.where(
            Ticket.status == status
        )

    statement = (
        statement
        .order_by(Ticket.created_at.desc())
        .offset(offset)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def update_ticket_status(
    db: Session,
    ticket_id: int,
    status: str,
    resolution: str | None = None,
) -> Ticket | None:
    """Update the status of an existing ticket."""

    if status not in ALLOWED_STATUSES:
        raise ValueError("Invalid ticket status.")

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        return None

    ticket.status = status

    if resolution is not None:
        ticket.resolution = resolution.strip() or None

    try:
        db.commit()
        db.refresh(ticket)

        return ticket

    except Exception:
        db.rollback()
        raise
