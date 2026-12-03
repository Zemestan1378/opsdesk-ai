
import traceback

from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    AgentRequest,
    TicketApprovalRequest,
)

from app.agent.agent import get_agent
from app.agent.approval import get_pending_ticket_store
from app.agent.tools import create_support_ticket


router = APIRouter(
    prefix="/api/v1",
    tags=["OpsDesk"],
)


# --------------------------------------------------
# ENDPOINT 1: Run Support Agent
# --------------------------------------------------

@router.post("/agent/run")
def run_agent(request: AgentRequest):
    """
    Run the IT support agent and prepare
    a ticket draft when escalation is needed.
    """

    try:
        agent = get_agent()

        result = agent.run(
            user_message=request.message
        )

        pending_ticket = result.pop(
            "pending_ticket",
            None,
        )

        # Store ticket draft and generate approval token.
        if pending_ticket:

            store = get_pending_ticket_store()

            approval_token = store.create(
                pending_ticket
            )

            result["ticket_confirmation"] = {
                "required": True,
                "approval_token": approval_token,
                "ticket_draft": pending_ticket,
                "message": (
                    "Review the ticket draft. "
                    "Submit your approval or rejection "
                    "to /api/v1/tickets/confirm."
                ),
            }

        else:
            result["ticket_confirmation"] = None

        return {
            "user_message": request.message,
            "agent_response": result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {str(error)}",
        ) from error


# --------------------------------------------------
# ENDPOINT 2: Approve or Reject Ticket
# --------------------------------------------------

@router.post("/tickets/confirm")
def confirm_ticket(request: TicketApprovalRequest):
    """
    Approve or reject a pending support ticket.

    Ticket creation happens only after explicit approval.
    """

    store = get_pending_ticket_store()

    # Case 1: User rejects the ticket.
    if request.approved is False:

        discarded = store.discard(
            request.approval_token
        )

        if not discarded:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Ticket draft was not found "
                    "or has expired."
                ),
            )

        return {
            "status": "rejected",
            "message": "Ticket draft was discarded.",
            "ticket": None,
        }

    # Case 2: User approves the ticket.
    draft = store.consume(
        request.approval_token
    )

    if draft is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Ticket draft was not found, "
                "has expired, or was already used."
            ),
        )

    try:
        result = create_support_ticket(
            **draft,
            user_approved=True,
        )

        if result.get("status") != "created":
            raise RuntimeError(
                "Ticket creation was not completed."
            )

        return {
            "status": "created",
            "message": "Support ticket created successfully.",
            "ticket": result["ticket"],
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Ticket creation failed: {str(error)}",
        ) from error
