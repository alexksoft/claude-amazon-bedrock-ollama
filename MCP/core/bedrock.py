import ollama
from typing import Optional, Union, Dict, List
from mcp.types import Tool, PromptMessage, TextContent


class Bedrock:
    """
    Drop-in replacement for the AWS Bedrock client, using Ollama instead.
    Keeps the same public interface so chat.py / cli_chat.py need no changes.
    """

    def __init__(self, region_name: str = "", model_id: str = "llama3.1", host: str = "http://localhost:11434"):
        self.model_id = model_id
        self.client = ollama.Client(host=host)

    def add_user_message(self, messages: list, content: Union[str, list]):
        if isinstance(content, str):
            messages.append({"role": "user", "content": content})
        else:
            # Convert Bedrock-style list parts to plain text for Ollama
            text = _parts_to_text(content)
            messages.append({"role": "user", "content": text})

    def add_assistant_message(self, messages: list, content: Union[str, list]):
        if isinstance(content, str):
            messages.append({"role": "assistant", "content": content})
        else:
            # Check if there are toolUse parts — convert to Ollama tool_calls format
            tool_calls = []
            text_parts = []

            for part in content:
                if "toolUse" in part:
                    tu = part["toolUse"]
                    tool_calls.append({
                        "id": tu["toolUseId"],
                        "function": {
                            "name": tu["name"],
                            "arguments": tu["input"],
                        }
                    })
                elif "text" in part:
                    text_parts.append(part["text"])

            msg = {
                "role": "assistant",
                "content": "\n".join(text_parts),
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls

            messages.append(msg)


    def chat(
        self,
        messages: list,
        system: Optional[str] = None,
        temperature: float = 1.0,
        stop_sequences: list = [],
        tools: Optional[list[Tool]] = None,
        tool_choice: str = "auto",
        text_editor: Optional[str] = None,
        thinking: bool = False,
    ) -> dict:

        ollama_messages = []

        # Prepend system message if provided
        if system:
            ollama_messages.append({"role": "system", "content": system})

        ollama_messages.extend(messages)

        params: Dict = {
            "model": self.model_id,
            "messages": ollama_messages,
            "options": {
                "temperature": temperature,
            },
            "stream": False,
        }

        if stop_sequences:
            params["options"]["stop"] = stop_sequences

        if tools:
            params["tools"] = to_ollama_tools(tools)

        response = self.client.chat(**params)

        msg = response.message
        parts = []
        stop_reason = "end_turn"

        # Text content
        if msg.content:
            parts.append({"text": msg.content})

        # Tool calls → convert to Bedrock-style toolUse blocks so downstream code works
        if msg.tool_calls:
            stop_reason = "tool_use"
            for i, tc in enumerate(msg.tool_calls):
                call_id = f"call_{i}_{tc.function.name}"
                parts.append({
                    "toolUse": {
                        "toolUseId": call_id,
                        "name": tc.function.name,
                        "input": tc.function.arguments if isinstance(tc.function.arguments, dict) else {},
                    }
                })

        # Map Ollama done_reason to Bedrock-style stop reasons
        if msg.tool_calls:
            stop_reason = "tool_use"
        elif getattr(response, "done_reason", "stop") == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        text_parts = [p.get("text", "") for p in parts if "text" in p]

        return {
            "parts": parts,
            "stop_reason": stop_reason,
            "text": "\n".join(text_parts),
        }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _parts_to_text(parts: list) -> str:
    """Extract plain text from Bedrock-style content parts."""
    texts = []
    for part in parts:
        if isinstance(part, dict):
            if "text" in part:
                texts.append(part["text"])
            elif "toolResult" in part:
                tr = part["toolResult"]
                for c in tr.get("content", []):
                    if "text" in c:
                        texts.append(c["text"])
    return "\n".join(texts)


def to_ollama_tools(tool_list: list[Tool]) -> list:
    """Convert MCP Tool list to Ollama tool format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": {
                    "type": "object",
                    "properties": tool.inputSchema.get("properties", {}),
                    "required": tool.inputSchema.get("required", []),
                },
            },
        }
        for tool in tool_list
    ]


# Keep the Bedrock name alias for to_bedrock_tools callers
def to_bedrock_tools(tool_list: list[Tool]):
    return to_ollama_tools(tool_list)


def to_bedrock_messages(messages: list[PromptMessage]) -> list[Dict]:
    """Convert MCP PromptMessages to Ollama/OpenAI message format."""
    return [
        {"role": m.role, "content": m.content.text}
        for m in messages
        if isinstance(m.content, TextContent)
    ]
