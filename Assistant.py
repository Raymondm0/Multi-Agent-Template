from typing import *
import os

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from dotenv import load_dotenv

from AgentStructures import Message, Orchestrator

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = OpenAIChatModel(
    "deepseek-reasoner",
    provider=DeepSeekProvider(api_key=api_key),
)

class AssistantAgent():
    """Assistant agent to aid Leader agent and gives feedback to whose requests"""
    def __init__(self,
                 name: str,
                 tool_box: Optional[Sequence[Callable]] = ()
                 ):
        self.name = name
        self.agent = Agent(
            model,
            # system_prompt=(
            #     ""
            # ),
            tools=tool_box,
        )
        self.message = Message()

    async def on_message(self, msg_received: Message) -> Message:
        """Parallel processing between leader and assistant"""
        try:
            print(f"assistant {self.name} running...")
            content = (f"Message from {msg_received.sender}: {msg_received.message}\n"
                   f"After you finish, please generate response")
            result = await self.agent.run(user_prompt=content)
            response = result.output
            return Message(sender=self.name, receiver=msg_received.sender, message=response)
        except Exception as e:
            return Message(sender=self.name, receiver=msg_received.sender, message=f"error: {str(e)}")
