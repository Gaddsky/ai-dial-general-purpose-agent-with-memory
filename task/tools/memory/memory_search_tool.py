import json
from itertools import groupby
from operator import attrgetter
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory._models import MemoryData
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams

_DESCRIPTION = """\
Use this tool to retrieve relevant long-term memories about the user via semantic 
search. Apply it when you need to recall user preferences, personal details, goals, 
or context previously stored to personalize responses or maintain continuity. 
Avoid using for general knowledge or session-specific data—search only for 
information explicitly saved about the user.
"""


class SearchMemoryTool(BaseTool):
    """
    Tool for searching long-term memories about the user.

    Performs semantic search over stored memories to find relevant information.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store


    @property
    def name(self) -> str:
        return "long_term_memory_search_tool"

    @property
    def description(self) -> str:
        return _DESCRIPTION

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Can be a question or keywords to find relevant memories."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of most relevant memories to return",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20
                }
            },
            "required": ["query"]
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        query = arguments["query"]
        top_k = arguments.get("top_k", 5)
        result = await self.memory_store.search_memories(tool_call_params.api_key, query, top_k)
        md_rows = []
        if not result:
            final_result = "No memories found."
        else:
            for category, group in groupby(
                    sorted(result, key=lambda entry: (entry.category, entry.importance)),
                    key=attrgetter("category")
            ):
                md_rows.append(f"# {category}")
                for memory_entry in group:
                    md_rows.append(f"### ID\n{memory_entry.id}")
                    md_rows.append(f"### IMPORTANCE\n{memory_entry.importance}")
                    md_rows.append(f"### CONTENT\n{memory_entry.content}")
                    md_rows.append(f"### TOPICS\n{", ".join(memory_entry.topics)}")
                    md_rows.append("\n\n")
                md_rows.append("\n\n")
            final_result = "\n".join(md_rows)
        tool_call_params.stage.append_content(final_result)
        return final_result
