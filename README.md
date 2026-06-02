# Multi-Agent Template

A multi-agent system built with **LangChain**, featuring a leader-agent architecture where a central Leader agent coordinates with multiple Assistant agents to handle user requests.

## Architecture

The system consists of three main components:

```
User → Leader Agent 
          ├──Assistant Agent1
          ├──Assistant Agent2
          ├──Assistant Agent3
          └──...
```

### Components

- **LeaderAgent**: The main orchestrator that interacts with users, manages conversation history, and delegates tasks to registered assistants. Built on LangChain's `ChatOpenAI` for LLM interaction.
- **AssistantAgent**: Worker agents that perform specific tasks requested by the Leader. Each assistant can be equipped with custom tool functions (via `tool_box`) that the LLM can invoke automatically using LangChain's `bind_tools()` mechanism.
- **Orchestrator**: Base class for agent registration and message routing.
- **HistorySum**: Base class providing conversation summarization capabilities using LangChain.

## Prerequisites

- Python 3.9+
- DeepSeek API key (or any OpenAI-compatible provider)

## Installation

1. Clone the repository:
```bash
git clone <https://github.com/Raymondm0/Multi-Agent-Template>
cd multi-agent-template
```

2. Install dependencies:

```bash 
pip install langchain-openai langchain-core python-dotenv 
```

3. Set up your DeepSeek API key:
   - Create a `.env` file in the project root
   - Add your API key:
```
DEEPSEEK_API_KEY=<your_api_key_here>
```

## File Structure

```
multi-agent-test/
├── AgentStructures.py   # Base classes: Message, Orchestrator, HistorySum
├── Assistant.py         # AssistantAgent implementation
├── Leader.py           # LeaderAgent implementation
├── main.py             # Entry point and example usage
└── .env                # API key configuration
```

## Usage

Run the main script to start the interactive session:

```bash
python main.py
```

### Example

```python
from Leader import LeaderAgent
from Assistant import AssistantAgent

# Create agents
leader = LeaderAgent()
assistant = AssistantAgent(name="material computation assistant")

# Register assistant with leader
leader.register(assistant)

# Run the leader (handles user input in a loop)
await leader.run_leader("Your question here")
```

## How It Works

### 1. LLM Integration
- Uses LangChain's `ChatOpenAI` to interface with DeepSeek's OpenAI-compatible API
- All models connect via `https://api.deepseek.com/v1` base URL
- Supports both `deepseek-v4-pro` (main agent) and `deepseek-reasoner` (summarization)

### 2. Message Routing
- `Message` objects carry `sender`, `receiver`, and `message` content
- Leader routes messages to registered assistants via `route()` method
- Assistants respond with their own `Message` objects

### 3. Conversation Management
- Leader maintains `user_history` as a list of LangChain `BaseMessage` objects
- Automatically summarizes conversations when history exceeds 6 messages
- Token usage is tracked from `response_metadata` for each run

### 4. Assistant Integration
- Assistants are registered with the Leader using `register()`
- Leader can query registered assistant names via `get_register_names()` — exposed as a LangChain tool the LLM can call
- Leader delegates tasks to assistants using `send_message(assistant_name, message)` — also a LangChain tool
- The Leader's model decides when to check available assistants and when to delegate, using the tool-calling loop

### 5. Tool Calling (LangChain `bind_tools`)
- **Leader tools**: `get_register_names` (discover available assistants) and `send_message` (delegate tasks). The Leader's `ChatOpenAI` model is bound with these tools, allowing it to autonomously decide when to query or delegate.
- **Assistant tools**: Custom callables passed via `tool_box` are converted to `StructuredTool` objects and bound to the assistant's model. The assistant can invoke them during task processing.
- **Tool-calling loop**: When the model returns `tool_calls`, the agent executes the requested tools and feeds results back into the conversation. This loop repeats until the model produces a final text response — matching Pydantic AI's built-in agent loop.

## Customization

### Adding a New Assistant with Tools

```python
# Define a tool function — the LLM will call it automatically when needed
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    weather_data = {"beijing": "Sunny, 25C", "paris": "Rainy, 18C"}
    return weather_data.get(city.lower(), "No data")

# Create a custom assistant with tools
weather_assistant = AssistantAgent(
    name="weather assistant",
    tool_box=[get_weather]
)

# Register with leader — the Leader can now delegate weather queries automatically
leader.register(weather_assistant)
```

When the user asks about weather, the Leader will:
1. Call `get_register_names` → discovers "weather assistant"
2. Call `send_message` to delegate the weather query
3. The assistant invokes `get_weather` tool and returns the result

### Changing the LLM Provider

To use a different OpenAI-compatible provider, update the `base_url` and `api_key` in each file:

```python
model = ChatOpenAI(
    model="your-model-name",
    api_key="your-api-key",
    base_url="https://your-provider.com/v1",
)
```

### Modifying System Prompts

Add system messages to the message list in `Leader.py` or `Assistant.py`:

```python
messages = [
    SystemMessage(content="Your custom system prompt here"),
    HumanMessage(content=user_input),
]
result = await self.agent.ainvoke(messages)
```

## Notes

- The system uses DeepSeek's models via LangChain's `ChatOpenAI` integration
- Conversation history is automatically summarized when length exceeds 6 messages
- Token usage is logged after each interaction via LangChain's response metadata
- Error handling is built into the message routing system

## Dependencies

| Package | Purpose |
|---------|---------|
| `langchain-openai` | ChatOpenAI client for LLM interaction |
| `langchain-core` | Core message types (HumanMessage, AIMessage, SystemMessage) |
| `python-dotenv` | Environment variable management |

## Future Enhancements

- Implement persistent conversation storage
- Add support for multiple LLM providers via LangChain's model abstraction
- Enhance error recovery and retry logic
- Add streaming support via LangChain's `.astream()` method
