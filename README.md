# Expense Tracker (LangGraph)

A chat-based expense tracker built with LangGraph, a local Ollama model and Streamlit.
Add, list, edit and delete expenses by chatting. Totals for today, week and month,
category chart, and a yes/no confirmation before delete or edit.

## Setup
1. Install Ollama and run: ollama pull llama3.2
2. pip install -r requirements.txt
3. python -m streamlit run app.py

## Files
- agent.py: tools, LangGraph graph, memory
- app.py: Streamlit interface
- data/: expenses.json and chat.db (created automatically, not uploaded)