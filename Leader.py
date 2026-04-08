from typing import *
import os

from pydantic_ai import Agent, RunContext, ModelMessage, ModelRequest, ModelResponse, UserPromptPart, TextPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from dotenv import load_dotenv

from Assistant import AssistantAgent
from AgentStructures import Message, Orchestrator, HistorySum

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = OpenAIChatModel(
    "deepseek-reasoner",
    provider=DeepSeekProvider(api_key=api_key),
)

class LeaderAgent(Orchestrator, HistorySum):
    """The leader agent that talks with user and calls assistants"""
    def __init__(self):
        super().__init__()
        self.name = "Leader"
        self.agent = Agent(
            model,
            system_prompt=(
                ""
            ),
            # tools=[self.send_message, self.get_register_names],
            history_processors=[self.summarize_conversation]
        )
        self.sum_agent = Agent(
            model,
            system_prompt=(
                "You're a secretary. "
                "Your work is to summarize the history conversation with the user. "
            ),
        )

        self.user_history: list[ModelMessage] = []
        self.tokens_last_run = 0
        self.total_tokens = 0
        self.message = Message()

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

    async def summarize_conversation(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        # if self.tokens_last_run > 150 or self.total_tokens > 1000:
        if len(self.user_history) > 6:
            print("summarizing history...")
            summary = await self.sum_agent.run(
                user_prompt="Now we have had a dialog, "
                            "please give me a short summary of the most important part of all your history answers. "
                            "This answer may not be shown to user, only for log",
                message_history=self.user_history[:-1]
            )
            processed_history = [summary.all_messages()[-2], summary.all_messages()[-1], messages[-1]]
            self.tokens_last_run = 0

            return processed_history
        return messages

    async def run_leader(self, user_input: str) -> str:
        """Answer the questions or reply requests from user. Call this function to activate the Leader agent"""
        print("leader running...")
        result = await self.agent.run(
            user_prompt=user_input,
            message_history=self.user_history
        )
        self.user_history = result.all_messages()
        self.tokens_last_run = result.usage().total_tokens
        self.total_tokens += result.usage().total_tokens
        print(
            f"tokens this run: {self.tokens_last_run}, "
            f"input tokens: {result.usage().input_tokens}, "
            f"total tokens:{self.total_tokens}"
        )

        return result.output

    async def route(self, message: Message) -> Message:
        """
        Route a message from sender to receiver, and then route the response from the receiver back to the sender.
        :param message: Message object containing content to send and sender, receiver information
        :return: Message object returned from receiver
        """
        try:
            if self.message.receiver in self.registered_agents.keys():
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
