import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


_DESCRIPTION = """\
This tool is designed for storing long-term, user-specific memories 
to enhance personalized interactions. Use it to save important, novel 
facts about the user, such as preferences, personal details, goals, and 
unique context (e.g., "enjoys hiking," "works remotely," "planning 
a wedding"). Only store information that is both new and relevant for 
future conversations—avoid duplicating existing memories or saving trivial, 
temporary, or generic data. Use this tool when you identify facts that 
could improve user experience, context retention, or task continuity across 
sessions. Do not use for transient session data or information not directly 
related to the user.
"""


class StoreMemoryTool(BaseTool):
    """
    Tool for storing long-term memories about the user.

    The orchestration LLM should extract important, novel facts about the user
    and store them using this tool. Examples:
    - User preferences (likes Python, prefers morning meetings)
    - Personal information (lives in Paris, works at Google)
    - Goals and plans (learning Spanish, traveling to Japan)
    - Important context (has a cat named Mittens)
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "long_term_memory_store_tool"

    @property
    def description(self) -> str:
        return _DESCRIPTION

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The memory content to store. Should be a clear, concise fact about the user."
                },
                "category": {
                    "type": "string",
                    "description": "Category of the info (e.g., 'preferences', 'personal_info', 'goals', 'plans', 'context')",
                    "default": "general"
                },
                "importance": {
                    "type": "number",
                    "description": "Importance score between 0 and 1. Higher means more important to remember.",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5
                },
                "topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Related topics or tags for the memory",
                    "default": []
                }
            },
            "required": ["content", "category"]
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        content = arguments["content"]
        category = arguments["category"]
        importance = arguments.get("importance", 0.5)
        topics = arguments.get("topics", [])
        result = await self.memory_store.add_memory(
            tool_call_params.api_key, content, importance, category, topics
        )
        tool_call_params.stage.append_content(result)
        return result
