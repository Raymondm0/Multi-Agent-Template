from typing import *
import os
import asyncio

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv

from AgentStructures import Message, Orchestrator

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com/v1",
)

class AssistantAgent():
    """Assistant agent to aid Leader agent and gives feedback to whose requests"""
    def __init__(self,
                 name: str,
                 tool_box: Optional[Sequence[Callable]] = ()
                 ):
        self.name = name
        self.tool_box = tool_box
        self.message = Message()

        # Convert callables to LangChain StructuredTool objects
        self._tools: list[StructuredTool] = []
        self._tool_map: dict[str, Callable] = {}
        for func in tool_box:
            tool = StructuredTool.from_function(
                func=func,
                name=func.__name__,
                description=func.__doc__ or f"Execute {func.__name__}",
            )
            self._tools.append(tool)
            self._tool_map[func.__name__] = func

        # Bind tools to model if any, otherwise use plain model
        if self._tools:
            self.agent = model.bind_tools(self._tools)
        else:
            self.agent = model

    async def _invoke_with_tools(self, messages: list) -> AIMessage:
        """Invoke the model with a tool-calling loop.

        Calls the model, executes any tool calls it requests, feeds results back,
        and repeats until the model produces a final text response.
        """
        response = await self.agent.ainvoke(messages)

        while isinstance(response, AIMessage) and response.tool_calls:
            tool_results: list[ToolMessage] = []
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call.get("args", {})

                if tool_name in self._tool_map:
                    try:
                        result = self._tool_map[tool_name](**tool_args)
                        if asyncio.iscoroutine(result):
                            result = await result
                        tool_results.append(ToolMessage(
                            content=str(result),
                            tool_call_id=tool_call["id"],
                        ))
                    except Exception as e:
                        tool_results.append(ToolMessage(
                            content=f"Error executing {tool_name}: {str(e)}",
                            tool_call_id=tool_call["id"],
                        ))
                else:
                    tool_results.append(ToolMessage(
                        content=f"Tool '{tool_name}' not found. Available tools: {list(self._tool_map.keys())}",
                        tool_call_id=tool_call["id"],
                    ))

            messages = messages + [response] + tool_results
            response = await self.agent.ainvoke(messages)

        return response

    async def on_message(self, msg_received: Message) -> Message:
        """Parallel processing between leader and assistant"""
        try:
            print(f"assistant {self.name} running...")
            content = (f"Message from {msg_received.sender}: {msg_received.message}\n"
                   f"After you finish, please generate response")
            messages: list = [HumanMessage(content=content)]
            result = await self._invoke_with_tools(messages)
            response = result.content
            return Message(sender=self.name, receiver=msg_received.sender, message=response)
        except Exception as e:
            return Message(sender=self.name, receiver=msg_received.sender, message=f"error: {str(e)}")
