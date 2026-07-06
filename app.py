import streamlit as st
import pandas as pd
import os
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver

# --- PAGE SETUP ---
st.set_page_config(page_title="AI Agent Team", layout="wide")
st.title("Multi-Agent Marketing Team")

with st.sidebar:
    st.header("API Credentials")
    openai_key = st.text_input("OpenAI API Key (Required)", type="password")
    anthropic_key = st.text_input("Anthropic API Key (Required)", type="password")
    google_key = st.text_input("Gemini API Key (Required)", type="password")

if not (openai_key and anthropic_key and google_key):
    st.warning("Please add all three API keys in the sidebar to run the app.")
    st.stop()

os.environ["OPENAI_API_KEY"] = openai_key
os.environ["ANTHROPIC_API_KEY"] = anthropic_key
os.environ["GOOGLE_API_KEY"] = google_key

# --- AI MEMORY ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    data_summary: str
    strategy: str

memory = MemorySaver()

# --- THE AI AGENTS ---
def data_analyst(state: AgentState):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"Analyze this marketing data and highlight traffic trends: {state['data_summary']}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=f"**Data Analyst:**\n{response.content}")], "data_summary": response.content}

def strategist(state: AgentState):
    llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0.3)
    prompt = f"Based on this data: {state['data_summary']}, suggest 2 A/B tests to improve CTR."
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=f"**Strategist:**\n{response.content}")], "strategy": response.content}

def copywriter(state: AgentState):
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.8)
    prompt = f"Using this strategy: {state['strategy']}, write 2 short social media posts."
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=f"**Copywriter:**\n{response.content}")]}

# --- THE WORKFLOW ---
workflow = StateGraph(AgentState)
workflow.add_node("data_analyst", data_analyst)
workflow.add_node("strategist", strategist)
workflow.add_node("copywriter", copywriter)

workflow.add_edge(START, "data_analyst")
workflow.add_edge("data_analyst", "strategist")
workflow.add_edge("strategist", "copywriter")
workflow.add_edge("copywriter", END)

app = workflow.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "marketing_demo"}}

# --- THE UPLOADER ---
uploaded_file = st.file_uploader("Upload Marketing CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Data Preview", df)
    
    if st.button("Run AI Analysis"):
        with st.spinner("Your AI team is analyzing the CSV..."):
            initial_state = {"messages": [], "data_summary": df.to_string(), "strategy": ""}
            result = app.invoke(initial_state, config)
            
            for message in result["messages"]:
                st.markdown(message.content)
                st.markdown("---")