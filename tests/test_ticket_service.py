
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import Ticket

from app.db.ticket_service import (
    create_ticket,
    get_ticket,
    list_tickets,
    update_ticket_status,
)


@pytest.fixture
def db_session():
    """
    Create an isolated in-memory SQLite database
    for each test.
    """

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
    )

    session = TestingSessionLocal()

    try:
        yield session

    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_create_ticket(db_session):
    ticket = create_ticket(
        db=db_session,
        title="VPN Authentication Failure",
        description="VPN login is failing.",
        category="vpn",
        priority="high",
        requester_name="Test User",
    )

    assert ticket.id is not None
    assert ticket.title == "VPN Authentication Failure"
    assert ticket.priority == "high"
    assert ticket.status == "open"


def test_get_ticket(db_session):
    created = create_ticket(
        db=db_session,
        title="Email Issue",
        description="Unable to access company email.",
    )

    ticket = get_ticket(
        db=db_session,
        ticket_id=created.id,
    )

    assert ticket is not None
    assert ticket.id == created.id
    assert ticket.title == "Email Issue"


def test_get_nonexistent_ticket(db_session):
    ticket = get_ticket(
        db=db_session,
        ticket_id=999,
    )

    assert ticket is None


def test_list_tickets_by_status(db_session):
    first = create_ticket(
        db=db_session,
        title="VPN Issue",
        description="VPN is unavailable.",
    )

    second = create_ticket(
        db=db_session,
        title="Email Issue",
        description="Email is unavailable.",
    )

    update_ticket_status(
        db=db_session,
        ticket_id=second.id,
        status="resolved",
    )

    open_tickets = list_tickets(
        db=db_session,
        status="open",
    )

    assert len(open_tickets) == 1
    assert open_tickets[0].id == first.id


def test_update_ticket_status(db_session):
    ticket = create_ticket(
        db=db_session,
        title="Network Issue",
        description="Network connection is unstable.",
    )

    updated = update_ticket_status(
        db=db_session,
        ticket_id=ticket.id,
        status="resolved",
        resolution="Network configuration was fixed.",
    )

    assert updated is not None
    assert updated.status == "resolved"
    assert updated.resolution == "Network configuration was fixed."


def test_reject_invalid_priority(db_session):
    with pytest.raises(ValueError):
        create_ticket(
            db=db_session,
            title="VPN Issue",
            description="VPN is not working.",
            priority="urgent",
        )


def test_reject_empty_ticket_title(db_session):
    with pytest.raises(ValueError):
        create_ticket(
            db=db_session,
            title="   ",
            description="VPN is not working.",
        )


def test_reject_invalid_ticket_status(db_session):
    with pytest.raises(ValueError):
        update_ticket_status(
            db=db_session,
            ticket_id=1,
            status="invalid_status",
        )
