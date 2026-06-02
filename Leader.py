from typing import *
import os
import asyncio

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool
from dotenv import load_dotenv

from Assistant import AssistantAgent
from AgentStructures import Message, Orchestrator, HistorySum

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com/v1",
)

class LeaderAgent(Orchestrator, HistorySum):
    """The leader agent that talks with user and calls assistants"""
    def __init__(self):
        super().__init__()
        self.name = "Leader"

        self.sum_agent = ChatOpenAI(
            model="deepseek-v4-pro",
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
        )

        self.user_history: list[BaseMessage] = []
        self.tokens_last_run = 0
        self.total_tokens = 0
        self.message = Message()

        # Build LangChain tools from Leader methods
        self._tools: list[StructuredTool] = []
        self._tool_map: dict[str, Callable] = {}

        # --- Tool: get_register_names ---
        get_names_tool = StructuredTool.from_function(
            func=self.get_register_names,
            name="get_register_names",
            description=(
                "Get the names of all registered assistant agents you can delegate work to. "
                "Returns a list of assistant name strings. If empty, no assistants are registered yet."
            ),
        )
        self._tools.append(get_names_tool)
        self._tool_map["get_register_names"] = self.get_register_names

        # --- Tool: send_message ---
        send_msg_tool = StructuredTool.from_function(
            coroutine=self._send_message_tool,
            name="send_message",
            description=(
                "Send a request to an assistant agent and get their reply. "
                "Use this when you need help from a specialist assistant. "
                "Args: assistant (str) — the name of the assistant to ask for help; "
                "message (str) — what you want to ask them to do."
            ),
        )
        self._tools.append(send_msg_tool)
        self._tool_map["send_message"] = self._send_message_tool

        # Bind tools to the main agent model
        self.agent = model.bind_tools(self._tools)

    async def _send_message_tool(self, assistant: str, message: str) -> str:
        """Async wrapper for send_message that matches the tool signature expected by the model."""
        return await self.send_message(assistant, message)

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
                        content=f"Tool '{tool_name}' not found. Available: {list(self._tool_map.keys())}",
                        tool_call_id=tool_call["id"],
                    ))

            messages = messages + [response] + tool_results
            response = await self.agent.ainvoke(messages)

        return response

    def register(self, agent: AssistantAgent) -> None:
        """
        Register agent to agent dict so that Leader agent can manage all assistants
        :param agent: The object of assistant agent
        """
        try:
            self.registered_agents[agent.name] = agent
        except Exception as e:
            print(str(e))

    def get_register_names(self) -> Sequence[str]:
        """
        Get names of all assistants you can call
        :return List of assistant names. If returned an empty list, no assistants are registered yet
        """
        print("leader checking registers")
        names = []
        for name in self.registered_agents.keys():
            names.append(name)
        return names

    async def summarize_conversation(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        if len(self.user_history) > 6:
            print("summarizing history...")
            summary_messages = [
                SystemMessage(content=(
                    "You're a secretary. "
                    "Your work is to summarize the history conversation with the user."
                )),
            ] + self.user_history[:-1] + [
                HumanMessage(content=(
                    "Now we have had a dialog, "
                    "please give me a short summary of the most important part of all your history answers. "
                    "This answer may not be shown to user, only for log"
                ))
            ]
            summary_response = await self.sum_agent.ainvoke(summary_messages)
            processed_history = [
                HumanMessage(content=f"[Conversation summary so far]: {summary_response.content}"),
                messages[-1],
            ]
            self.tokens_last_run = 0
            return processed_history
        return messages

    async def run_leader(self, user_input: str) -> str:
        """Answer the questions or reply requests from user. Call this function to activate the Leader agent"""
        print("leader running...")

        # Apply history summarization before building the full message list
        processed_history = await self.summarize_conversation(self.user_history)

        # Build messages with processed history + new user input
        messages = processed_history + [HumanMessage(content=user_input)]

        result = await self._invoke_with_tools(messages)

        self.user_history = messages + [result]
        self.tokens_last_run = result.response_metadata.get("token_usage", {}).get("total_tokens", 0)
        input_tokens = result.response_metadata.get("token_usage", {}).get("prompt_tokens", 0)
        self.total_tokens += self.tokens_last_run
        print(
            f"tokens this run: {self.tokens_last_run}, "
            f"input tokens: {input_tokens}, "
            f"total tokens:{self.total_tokens}"
        )

        return result.content

    async def route(self, message: Message) -> Message:
        """
        Route a message from sender to receiver, and then route the response from the receiver back to the sender.
        :param message: Message object containing content to send and sender, receiver information
        :return: Message object returned from receiver
        """
        try:
            if message.receiver in self.registered_agents.keys():
                target_assistant = self.registered_agents[message.receiver]
                response = await target_assistant.on_message(message)
                if response.receiver == self.name:
                    return response
                else:
                    print("The response message failed to route back")
                    raise Exception("The response message failed to route back")
            else:
                print("Assistant not found, check your registers")
                raise Exception("Assistant not found, check your registers")
        except Exception as e:
            return Message(sender="System", receiver=self.name, message=f"error:{str(e)}")

    async def send_message(self, assistant: str, message: str) -> str:
        """
        Send request to assistant when necessary.
        :param assistant: The name of the assistant you want to ask him for help
        :param message: What do you want to ask him to do
        :return: The reply from the assistant. Sometimes their maybe some issues, don't worry and just seek the user for
        help.
        """
        try:
            self.message = Message(sender=self.name, receiver=assistant, message=message)
            print("leader seeking assistant...")
            response_msg = await self.route(self.message)
            return response_msg.message
        except Exception as e:
            return f"error: {str(e)}"
