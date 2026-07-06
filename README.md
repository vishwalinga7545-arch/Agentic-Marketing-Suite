# Agentic Marketing Suite: Multi-Model Marketing Strategist

Agentic Marketing Suite is an advanced, production-ready AI application built with `LangGraph` and `Streamlit`. Designed to transform raw marketing data into high-converting campaigns, this project bridges deep domain expertise in search engine optimization and performance marketing with cutting-edge AI orchestration.

By utilizing a multi-agent state graph, the system automates complex data analysis, structured A/B test generation, and rapid ad copywriting under a single, cohesive user interface.

## System Architecture & Multi-Model Routing

Instead of relying on a single monolithic LLM, this application employs **Model Routing**—assigning specific tasks to the AI models best suited for them. The agents communicate via a shared LangGraph `AgentState`.

```text
[START]
   │
   ▼
[Data Analyst Node] ──► (OpenAI gpt-4o-mini) Extracts traffic trends & performance anomalies with high precision.
   │
   ▼
[Strategist Node]   ──► (Anthropic Claude 3.5 Sonnet) Formulates campaign angles and 2 data-driven A/B tests using advanced reasoning.
   │
   ▼
[Copywriter Node]   ──► (Google Gemini 1.5 Flash) Transforms the strategy into high-converting social media copy with rapid creativity.
   │
   ▼
 [END]
