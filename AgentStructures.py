import dataclasses
from typing import *
import os

from pydantic_ai import Agent, ModelMessage, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY")

model = OpenAIChatModel(
    "deepseek-reasoner",
    provider=DeepSeekProvider(api_key=api_key),
)

class Message:
    """Saves the information of your message like an email so that it could be sent out and received successfully"""
    def __init__(self,
                 sender: str = None,
                 receiver: str = None,
                 message: str = None
                 ):
        self.sender = sender
        self.receiver = receiver
        self.message = message

class Orchestrator():
    """Prototype for cross agent communication and component management"""
    def __init__(self):
        self.registered_agents = {} # agent.name: agent object

    def register(self, agent):
        pass

    def get_register_names(self) -> Sequence[str]:
        pass

    def route(self, message: Message) -> Message:
        pass

class HistorySum:
    def __init__(self):
        self.sum_agent = Agent()

    async def summarize_conversation(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        pass
