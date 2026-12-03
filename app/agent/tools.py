
from app.rag.retriever import get_retriever

from app.db.database import SessionLocal
from app.db.ticket_service import (
    create_ticket,
    get_ticket,
)


# --------------------------------------------------
# TOOL 1: Search Knowledge Base
# --------------------------------------------------

def search_knowledge_base(
    query: str,
    top_k: int = 4,
) -> dict:
    """
    Search IT support documentation semantically.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    retriever = get_retriever()

    results = retriever.search(
        query=query,
        top_k=top_k,
    )

    return {
        "query": query,
        "results_count": len(results),
        "results": [
            {
                "text": item["text"],
                "source": item["metadata"].get("source"),
                "page": item["metadata"].get("page"),
                "distance": round(
                    float(item["distance"]), 4
                ),
            }
            for item in results
        ],
    }


# --------------------------------------------------
# TOOL 2: Check Service Status
# --------------------------------------------------

# Demo service registry.
# These values are simulated, not real monitoring data.

SERVICE_STATUS = {
    "vpn": {
        "status": "operational",
        "description": "VPN service is operational in the demo environment.",
    },
    "email": {
        "status": "operational",
        "description": "Email service is operational in the demo environment.",
    },
    "network": {
        "status": "degraded",
        "description": "Network service has simulated performance issues.",
    },
    "identity": {
        "status": "operational",
        "description": "Identity service is operational in the demo environment.",
    },
}


def check_service_status(service_name: str) -> dict:
    """
    Check the simulated status of an IT service.
    """

    if not service_name or not service_name.strip():
        raise ValueError("Service name cannot be empty.")

    normalized_name = service_name.strip().lower()

    service = SERVICE_STATUS.get(normalized_name)

    if service is None:
        return {
            "service": normalized_name,
            "status": "unknown",
            "message": "Service not found in the demo registry.",
            "data_source": "simulated",
        }

    return {
        "service": normalized_name,
        **service,
        "data_source": "simulated",
    }


# --------------------------------------------------
# TOOL 3: Create Support Ticket

def create_support_ticket(
    title: str = "",
    description: str = "",
    category: str = "general",
    priority: str = "medium",
    requester_name: str | None = None,
    user_approved: bool = False,
) -> dict:
    """
    Prepare a support ticket draft.
    Actual creation requires explicit user approval.
    """

    # Validate required information.
    title = title.strip() if isinstance(title, str) else ""
    description = (
        description.strip()
        if isinstance(description, str)
        else ""
    )

    missing_fields = []

    if not title:
        missing_fields.append("title")

    if not description:
        missing_fields.append("description")

    # Ask for missing information instead of creating
    # an incomplete ticket draft.
    if missing_fields:
        return {
            "status": "needs_information",
            "missing_fields": missing_fields,
            "message": (
                "The ticket cannot be prepared yet. "
                "Please ask the user for the missing information."
            ),
        }

    # Explicit approval is mandatory.
    if user_approved is not True:
        return {
            "status": "confirmation_required",
            "message": (
                "Ticket draft is ready. "
                "User approval is required before creation."
            ),
            "ticket_draft": {
                "title": title,
                "description": description,
                "category": category,
                "priority": priority,
                "requester_name": requester_name,
            },
        }

    # Create ticket in SQLite after approval.
    db = SessionLocal()

    try:
        ticket = create_ticket(
            db=db,
            title=title,
            description=description,
            category=category,
            priority=priority,
            requester_name=requester_name,
        )

        return {
            "status": "created",
            "ticket": {
                "id": ticket.id,
                "title": ticket.title,
                "category": ticket.category,
                "priority": ticket.priority,
                "status": ticket.status,
            },
        }

    finally:
        db.close()

# --------------------------------------------------
def create_support_ticket(
    title: str,
    description: str,
    category: str = "general",
    priority: str = "medium",
    requester_name: str | None = None,
    user_approved: bool = False,
) -> dict:
    """
    Create a support ticket only after explicit
    user approval.

    user_approved must be supplied by the application
    after checking the user's confirmation.
    The LLM must never control this value.
    """

    # Human-in-the-loop safety check.
    if user_approved is not True:
        return {
            "status": "confirmation_required",
            "message": (
                "Ticket creation requires explicit "
                "user confirmation."
            ),
            "ticket_draft": {
                "title": title,
                "description": description,
                "category": category,
                "priority": priority,
                "requester_name": requester_name,
            },
        }

    db = SessionLocal()

    try:
        ticket = create_ticket(
            db=db,
            title=title,
            description=description,
            category=category,
            priority=priority,
            requester_name=requester_name,
        )

        return {
            "status": "created",
            "ticket": {
                "id": ticket.id,
                "title": ticket.title,
                "category": ticket.category,
                "priority": ticket.priority,
                "status": ticket.status,
            },
        }

    finally:
        db.close()


# --------------------------------------------------
# TOOL 4: Get Ticket Details
# --------------------------------------------------

def get_ticket_status(ticket_id: int) -> dict:
    """
    Retrieve the current status of a support ticket.
    """

    if ticket_id <= 0:
        raise ValueError("Ticket ID must be positive.")

    db = SessionLocal()

    try:
        ticket = get_ticket(
            db=db,
            ticket_id=ticket_id,
        )

        if ticket is None:
            return {
                "status": "not_found",
                "message": f"Ticket {ticket_id} was not found.",
            }

        return {
            "status": "found",
            "ticket": {
                "id": ticket.id,
                "title": ticket.title,
                "description": ticket.description,
                "category": ticket.category,
                "priority": ticket.priority,
                "ticket_status": ticket.status,
                "resolution": ticket.resolution,
                "created_at": (
                    ticket.created_at.isoformat()
                    if ticket.created_at else None
                ),
            },
        }

    finally:
        db.close()
