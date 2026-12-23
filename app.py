"""Streamlit frontend for the Expense Tracker agent."""

import pandas as pd
import streamlit as st
from langgraph.types import Command

from agent import CONFIG, graph, load_expenses

st.set_page_config(page_title="Expense Tracker", page_icon="💰", layout="wide")
st.title("💰 Expense Tracker")
st.write("")


def get_pending_question():
    """Return the question the graph is waiting on (or None)."""
    state = graph.get_state(CONFIG)
    for task in state.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def send_answer(answer):
    """Resume the paused graph with the user's yes/no answer."""
    graph.invoke(Command(resume=answer), CONFIG)
    st.rerun()


chat_col, spacer, table_col = st.columns([5, 0.5, 4])

with chat_col:
    st.subheader("Chat")
    chat_box = st.container(height=480, border=False)
    with chat_box:
        for message in graph.get_state(CONFIG).values.get("messages", []):
            if message.type in ["human", "ai"] and message.content:
                with st.chat_message(message.type):
                    st.write(message.content)

    pending = get_pending_question()
    if pending:
        st.warning(pending)
        yes_col, no_col = st.columns(2)
        if yes_col.button("Yes", use_container_width=True):
            send_answer("yes")
        if no_col.button("No", use_container_width=True):
            send_answer("no")

with table_col:
    st.subheader("Expenses")
    data = load_expenses()
    if data:
        st.dataframe(data, use_container_width=True, height=380)
        total = sum(e["quantity"] * e["price"] for e in data)
        st.metric("Total", f"Rs {total}")

        category_totals = {}
        for entry in data:
            category = entry.get("category", "other")
            category_totals[category] = (
                category_totals.get(category, 0) + entry["quantity"] * entry["price"]
            )

        st.subheader("Spending by category")
        st.bar_chart(pd.Series(category_totals))
    else:
        st.write("No expenses yet")

user_input = st.chat_input(
    "e.g. add lunch quantity 1 price 300",
    disabled=bool(get_pending_question()),
)
if user_input:
    with st.spinner("Thinking..."):
        graph.invoke({"messages": [("user", user_input)]}, CONFIG)
    st.rerun()