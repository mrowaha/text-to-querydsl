import logging
from typing import override, Optional
from agents.lifecycle import AgentHooks


class LoggingHook(AgentHooks):

    @staticmethod
    def create_with_logger(
        name: str,
        *,
        level: int = logging.DEBUG,
        file_path: Optional[str] = None,
        stdout: bool = False,

    ) -> "LoggingHook":
        logger = logging.getLogger(name)
        logger.setLevel(level)

        logging_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        if file_path is not None:
            file_handler = logging.FileHandler(file_path)
            file_handler.setLevel(level)
            file_handler.setFormatter(logging_formatter)
            logger.addHandler(file_handler)

        if stdout:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(level)
            stream_handler.setFormatter(logging_formatter)
            logger.addHandler(stream_handler)

        hook = LoggingHook()
        hook.set_logger(logger)
        return hook

    def set_logger(self, logger: logging.Logger):
        self._logger = logger

    @override
    async def on_start(self, context, agent):
        self._logger.debug(f"agent={agent.name} started")

    @override
    async def on_end(self, context, agent, output):
        self._logger.debug(f"agent={agent.name} ended with output:\n{output}")

    @override
    async def on_tool_start(self, context, agent, tool):
        context.context['logger'] = self._logger
        self._logger.debug(
            f"agent={agent.name} tool start: {tool.name}")

    @override
    async def on_tool_end(self, context, agent, tool, result):
        self._logger.debug(
            f"agent={agent.name} tool end: {tool.name} with result\n{result}")
