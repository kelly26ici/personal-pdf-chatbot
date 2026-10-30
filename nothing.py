from warnings import filterwarnings

from langchain.agents import create_agent
from langchain_core._api import LangChainBetaWarning
from langchain_core.messages import HumanMessage

categories = [UserWarning, LangChainBetaWarning]
for category in categories:
    filterwarnings("ignore", category=category)


def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"It's always sunny in {city}."


agent = create_agent(
    model="nvidia:stepfun-ai/step-5-preview",
    tools=[get_weather],
)
stream = agent.stream_events(
    {"messages": [HumanMessage(content="What's the weather in Nairobi?")]}, version="v3"
)

for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)
