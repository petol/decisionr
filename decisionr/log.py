import logging
import sys
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("decisionr")


class ToolLoggingHandler(BaseCallbackHandler):
    """Logs tool invocations and their results."""

    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self.agent_id = agent_id

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        tool_name = serialized.get("name", "tool")
        logger.info("[%s] → %s: %s", self.agent_id, tool_name, input_str[:120])

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        text = str(output)
        logger.info("[%s] ← tool result (%d chars)", self.agent_id, len(text))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        logger.warning("[%s] ✗ tool error: %s", self.agent_id, error)
