
from pydantic import BaseModel, Field


class AgentRequest(BaseModel):
    """User message sent to the support agent."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User's IT support request",
    )


class TicketApprovalRequest(BaseModel):
    """User decision for a pending support ticket."""

    approval_token: str = Field(
        ...,
        min_length=32,
        max_length=256,
        description="One-time ticket approval token",
    )

    approved: bool = Field(
        ...,
        description="Whether the user approves ticket creation",
    )
