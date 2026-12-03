
import json

from app.llm.ollama_client import get_ollama_client

from app.agent.tools import (
    search_knowledge_base,
    check_service_status,
    create_support_ticket,
    get_ticket_status,
)


SYSTEM_PROMPT = """
You are OpsDesk AI, an intelligent IT support assistant.

Your job is to help employees troubleshoot IT problems.

You have access to four tools:

1. search_knowledge_base
   Search IT documentation for troubleshooting instructions.

2. check_service_status
   Check the status of a registered IT service.

3. create_support_ticket
   Prepare a support ticket draft for user approval.

4. get_ticket_status
   Retrieve the current status of an existing ticket.

IMPORTANT RULES:

- Use the knowledge base when answering technical questions.
- Do not invent troubleshooting instructions.
- Use service status information only when returned by the tool.
- Service status data is simulated in this MVP.
- Never claim simulated service data is real monitoring data.
- Use ticket lookup when the user provides a ticket ID.
- A ticket draft is NOT a created ticket.
- Never claim a ticket has been created unless the application confirms it.
- Ticket creation requires explicit user approval.
- Never attempt to bypass the application's approval process.
- A ticket must have a non-empty title and description.
- If ticket information is incomplete, ask the user for missing details.
- Do not invent missing ticket information.
- Cite document filenames when using knowledge base results.
- Respond in the same language as the user.
- Be clear, professional and concise.
"""


class SupportAgent:

    def __init__(self):

        self.llm = get_ollama_client()

        # Registered Python functions.
        self.tool_handlers = {
            "search_knowledge_base": search_knowledge_base,
            "check_service_status": check_service_status,
            "create_support_ticket": create_support_ticket,
            "get_ticket_status": get_ticket_status,
        }

        # Tool definitions sent to Qwen.
        self.tool_schemas = [

            # Tool 1: Search Knowledge Base
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": (
                        "Search IT support documentation "
                        "for troubleshooting instructions."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query",
                            },
                            "top_k": {
                                "type": "integer",
                                "description": (
                                    "Number of relevant chunks"
                                ),
                            },
                        },
                        "required": ["query"],
                    },
                },
            },

            # Tool 2: Check Service Status
            {
                "type": "function",
                "function": {
                    "name": "check_service_status",
                    "description": (
                        "Check the simulated status of an IT service "
                        "such as VPN, email, network or identity."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service_name": {
                                "type": "string",
                                "description": "Name of the IT service",
                            },
                        },
                        "required": ["service_name"],
                    },
                },
            },

            # Tool 3: Prepare Support Ticket
            {
                "type": "function",
                "function": {
                    "name": "create_support_ticket",
                    "description": (
                        "Prepare a support ticket draft when the user "
                        "requests escalation or ticket creation. "
                        "This tool does not create a database ticket. "
                        "Explicit user approval is required later."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Ticket title",
                            },
                            "description": {
                                "type": "string",
                                "description": "Problem description",
                            },
                            "category": {
                                "type": "string",
                                "description": (
                                    "Category such as vpn, network, "
                                    "email or hardware"
                                ),
                            },
                            "priority": {
                                "type": "string",
                                "enum": [
                                    "low",
                                    "medium",
                                    "high",
                                    "critical",
                                ],
                                "description": "Ticket priority",
                            },
                            "requester_name": {
                                "type": "string",
                                "description": "Employee name",
                            },
                        },
                        "required": [
                            "title",
                            "description",
                        ],
                    },
                },
            },

            # Tool 4: Get Ticket Status
            {
                "type": "function",
                "function": {
                    "name": "get_ticket_status",
                    "description": (
                        "Retrieve a support ticket using "
                        "its numeric ticket ID."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticket_id": {
                                "type": "integer",
                                "description": "The ticket ID",
                            },
                        },
                        "required": ["ticket_id"],
                    },
                },
            },
        ]

    def run(self, user_message: str) -> dict:
        """
        Execute the agent reasoning and tool-calling loop.
        """

        if not user_message or not user_message.strip():
            raise ValueError("User message cannot be empty.")

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_message.strip(),
            },
        ]

        tools_used = []
        tool_results = []
        pending_ticket = None

        max_tool_rounds = 4

        for _ in range(max_tool_rounds):

            # Ask Qwen to respond or select a tool.
            assistant_message = self.llm.chat(
                messages=messages,
                tools=self.tool_schemas,
            )

            # Preserve assistant response in conversation history.
            messages.append(assistant_message)

            tool_calls = assistant_message.get("tool_calls") or []

            # Model has finished calling tools.
            if not tool_calls:

                return {
                    "answer": assistant_message.get("content", ""),
                    "tools_used": tools_used,
                    "tool_results": tool_results,
                    "pending_ticket": pending_ticket,
                }

            # Execute requested tools.
            for tool_call in tool_calls:

                function = tool_call.get("function", {})

                tool_name = function.get("name")
                arguments = function.get("arguments") or {}

                # Validate tool arguments.
                if not isinstance(arguments, dict):

                    result = {
                        "status": "error",
                        "error": "Tool arguments must be an object.",
                    }

                elif tool_name not in self.tool_handlers:

                    result = {
                        "status": "error",
                        "error": f"Unknown tool: {tool_name}",
                    }

                else:

                    try:
                        handler = self.tool_handlers[tool_name]

                        if tool_name == "create_support_ticket":

                            # The model cannot approve its own ticket.
                            # Ignore any approval argument supplied by it.
                            arguments = {
                                key: value
                                for key, value in arguments.items()
                                if key != "user_approved"
                            }

                            result = handler(
                                **arguments,
                                user_approved=False,
                            )

                        else:
                            result = handler(**arguments)

                        tools_used.append(tool_name)

                    except Exception as error:

                        result = {
                            "status": "error",
                            "error": str(error),
                        }

                # ------------------------------------------
                # Validate generated ticket draft
                # ------------------------------------------

                if (
                    tool_name == "create_support_ticket"
                    and isinstance(result, dict)
                    and result.get("status") == "confirmation_required"
                ):

                    draft = result.get("ticket_draft")

                    if not isinstance(draft, dict):

                        result = {
                            "status": "needs_information",
                            "missing_fields": [
                                "title",
                                "description",
                            ],
                            "message": (
                                "A valid ticket draft was not provided. "
                                "Ask the user for the missing information."
                            ),
                        }

                    else:

                        title = draft.get("title")
                        description = draft.get("description")

                        missing_fields = []

                        if (
                            not isinstance(title, str)
                            or not title.strip()
                        ):
                            missing_fields.append("title")

                        if (
                            not isinstance(description, str)
                            or not description.strip()
                        ):
                            missing_fields.append("description")

                        if missing_fields:

                            result = {
                                "status": "needs_information",
                                "missing_fields": missing_fields,
                                "message": (
                                    "The ticket is incomplete. "
                                    "Ask the user for missing information."
                                ),
                            }

                        else:

                            # Normalize the approved draft fields.
                            pending_ticket = {
                                "title": title.strip(),
                                "description": description.strip(),
                                "category": (
                                    draft.get("category") or "general"
                                ),
                                "priority": (
                                    draft.get("priority") or "medium"
                                ),
                                "requester_name": (
                                    draft.get("requester_name")
                                ),
                            }

                            result["ticket_draft"] = pending_ticket

                # ------------------------------------------
                # Save tool execution result
                # ------------------------------------------

                tool_results.append({
                    "tool": tool_name,
                    "result": result,
                })

                # Return actual tool result to Ollama.
                messages.append({
                    "role": "tool",
                    "tool_name": str(tool_name or "unknown"),
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                        default=str,
                    ),
                })

        # ------------------------------------------
        # Maximum tool rounds reached
        # ------------------------------------------

        messages.append({
            "role": "user",
            "content": (
                "Provide your final response using the tool results "
                "already received. Do not request additional tools."
            ),
        })

        final_message = self.llm.chat(
            messages=messages,
            tools=[],
        )

        return {
            "answer": final_message.get("content", ""),
            "tools_used": tools_used,
            "tool_results": tool_results,
            "pending_ticket": pending_ticket,
        }


_agent = None


def get_agent() -> SupportAgent:
    global _agent

    if _agent is None:
        _agent = SupportAgent()

    return _agent
