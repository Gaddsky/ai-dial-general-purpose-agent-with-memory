from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams

_DESCRIPTION = """\
Use this tool to permanently delete all long-term user memories from the system. 
Apply only when the user requests full data removal or privacy reset. 
This action cannot be undone—ensure confirmation before proceeding. Do not use for 
partial or temporary data deletion; it erases all stored user-specific information.
"""


class DeleteMemoryTool(BaseTool):
    """
    Tool for deleting all long-term memories about the user.

    This permanently removes all stored memories from the system.
    Use with caution - this action cannot be undone.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "long_term_memory_delete_tool"

    @property
    def description(self) -> str:
        return _DESCRIPTION

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "required": []
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        result = await self.memory_store.delete_all_memories(tool_call_params.api_key)
        tool_call_params.stage.append_content(result)
        return result