"""Expense Tracker agent built with LangGraph and a local Ollama model."""

import json
import os
import sqlite3
from datetime import datetime, timedelta

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

# ---------------------------------------------------------------
# Storage: expenses in a JSON file, chat history in SQLite
# ---------------------------------------------------------------
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "expenses.json")
CHAT_DB = os.path.join(DATA_DIR, "chat.db")
os.makedirs(DATA_DIR, exist_ok=True)


def save_expenses():
    """Write the current expenses list to the JSON file."""
    with open(DATA_FILE, "w") as f:
        json.dump(expenses, f)


def load_expenses():
    """Read expenses from the JSON file (empty list if no file yet)."""
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return []


expenses = load_expenses()


# ---------------------------------------------------------------
# Tools
# ---------------------------------------------------------------
@tool
def add_expense(item: str, quantity: int, price: int,
                category: str = "other", days_ago: int = 0) -> str:
    """Add an expense. category is a short lowercase word like food, travel,
    shopping, bills, other. days_ago is 0 for today, 1 for yesterday.
    Use only when the user gives the item name and price."""
    category = category.lower().strip()
    if not item.strip():
        return "Item name is missing. Try: add bill quantity 1 price 6000"
    if quantity <= 0 or price <= 0:
        return "Quantity and price must be greater than zero"

    if days_ago:
        day = datetime.now() - timedelta(days=days_ago)
        timestamp = day.strftime("%Y-%m-%d") + " 12:00"
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    expenses.append({
        "item": item,
        "quantity": quantity,
        "price": price,
        "category": category,
        "date": timestamp,
    })
    save_expenses()
    return (f"Added: {item}, {quantity} x {price} = {quantity * price} "
            f"[{category}] ({timestamp[:10]})")


@tool
def list_expenses() -> str:
    """Show all expenses with their line totals."""
    if not expenses:
        return "No expenses yet"
    lines = []
    for entry in expenses:
        category = entry.get("category", "other")
        lines.append(
            f"{entry['date']} | {entry['item']} [{category}]: "
            f"{entry['quantity']} x {entry['price']} = "
            f"{entry['quantity'] * entry['price']}"
        )
    return "\n".join(lines)


@tool
def get_total() -> str:
    """Get the total of all expenses."""
    if not expenses:
        return "No expenses yet"
    total = sum(e["quantity"] * e["price"] for e in expenses)
    return f"Total: {total}"


@tool
def get_today_total() -> str:
    """Get the total of all expenses of today."""
    today = datetime.now().strftime("%Y-%m-%d")
    total = 0
    for entry in expenses:
        if entry["date"].startswith(today):
            total += entry["quantity"] * entry["price"]
    return f"Today total: {total}"


@tool
def get_week_total() -> str:
    """Get the total of all expenses of the last 7 days."""
    start_date = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
    total = 0
    for entry in expenses:
        if entry["date"][:10] >= start_date:
            total += entry["quantity"] * entry["price"]
    return f"Last 7 days total: {total}"


@tool
def get_month_total() -> str:
    """Get the total of all expenses of the current month."""
    current_month = datetime.now().strftime("%Y-%m")
    total = 0
    for entry in expenses:
        if entry["date"].startswith(current_month):
            total += entry["quantity"] * entry["price"]
    return f"This month total: {total}"


@tool
def delete_expense(item: str) -> str:
    """Delete an expense by its item name."""
    for entry in expenses:
        if entry["item"].lower() == item.lower():
            # Pause the graph and ask the user for confirmation
            answer = interrupt(f"Delete '{item}'? (yes/no)")
            if str(answer).lower() != "yes":
                return "Delete cancelled"
            expenses.remove(entry)
            save_expenses()
            return f"Deleted : {item}"
    return f"No expense found named : {item}"


@tool
def edit_expense(item: str, quantity: int = 0, price: int = 0) -> str:
    """Edit the quantity and/or price of an existing expense by item name.
    Use 0 for a value that should not change."""
    for entry in reversed(expenses):  # newest match first
        if entry["item"].lower() == item.lower():
            new_quantity = quantity if quantity > 0 else entry["quantity"]
            new_price = price if price > 0 else entry["price"]
            answer = interrupt(
                f"Change '{item}' from {entry['quantity']} x {entry['price']} "
                f"to {new_quantity} x {new_price}? (yes/no)"
            )
            if str(answer).lower() != "yes":
                return "Edit cancelled"
            entry["quantity"] = new_quantity
            entry["price"] = new_price
            save_expenses()
            return (f"Updated: {item}, {new_quantity} x {new_price} = "
                    f"{new_quantity * new_price}")
    return f"No expense found named {item}"


ALL_TOOLS = [add_expense, list_expenses, get_total, get_today_total,
             get_week_total, get_month_total, delete_expense, edit_expense]
TOOL_NAMES = [t.name for t in ALL_TOOLS]

# ---------------------------------------------------------------
# Model (a separate tool set for each kind of request keeps the
# small local model from picking the wrong tool)
# ---------------------------------------------------------------
model = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434")
model_with_read_tools = model.bind_tools(
    [list_expenses, get_total, get_today_total, get_week_total, get_month_total])
model_with_add_tool = model.bind_tools([add_expense])
model_with_delete_tool = model.bind_tools([delete_expense])
model_with_edit_tool = model.bind_tools([edit_expense])

QUERY_KEYWORDS = ["spent", "expense", "total", "show", "add", "bought", "paid",
                  "list", "price", "rs", "today", "week", "month"]
ADD_KEYWORDS = ["add", "spent", "bought", "paid"]
EDIT_KEYWORDS = ["edit", "change", "update", "correct"]


# ---------------------------------------------------------------
# Graph
# ---------------------------------------------------------------
def assistant(state: MessagesState):
    """Main node: route the user's message to the right tool set."""
    last = state["messages"][-1]

    # A tool just ran: show its result directly (no model rewrite)
    if last.type == "tool" and last.name in TOOL_NAMES:
        return {"messages": [("ai", last.content)]}

    user_message = [m for m in state["messages"] if m.type == "human"][-1]
    text = user_message.content.lower()
    has_number = any(c.isdigit() for c in text)

    if "delete" in text or "remove" in text:
        system_prompt = ("system", "Call delete_expense with the item name only.")
        return {"messages": [model_with_delete_tool.invoke(
            [system_prompt, user_message])]}

    if any(word in text for word in EDIT_KEYWORDS):
        system_prompt = ("system",
            "Call edit_expense with the item name. Put the new quantity in "
            "quantity and the new price in price. Use 0 for anything not mentioned.")
        return {"messages": [model_with_edit_tool.invoke(
            [system_prompt, user_message])]}

    if has_number and any(word in text for word in ADD_KEYWORDS):
        system_prompt = ("system",
            "Call add_expense with item, quantity, price and category. "
            "Category is a short lowercase word such as food, travel, shopping, "
            "bills or other. If quantity is not said, use 1. "
            "If the user says yesterday use days_ago=1, if they say 5 days ago "
            "use days_ago=5, and so on. Otherwise leave days_ago as 0.")
        return {"messages": [model_with_add_tool.invoke(
            [system_prompt, user_message])]}

    if any(word in text for word in QUERY_KEYWORDS):
        system_prompt = ("system",
            "Use list_expenses to list all, get_total for the all-time total, "
            "get_today_total for today, get_week_total for the last 7 days, "
            "get_month_total for this month. If the user wants to add an "
            "expense but gave no item and price, ask for them. "
            "Never invent items or prices.")
        return {"messages": [model_with_read_tools.invoke(
            [system_prompt, user_message])]}

    system_prompt = ("system", "You are a friendly assistant. Reply in one short sentence.")
    return {"messages": [model.invoke([system_prompt, user_message])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(ALL_TOOLS))
builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

connection = sqlite3.connect(CHAT_DB, check_same_thread=False)
graph = builder.compile(checkpointer=SqliteSaver(connection))
CONFIG = {"configurable": {"thread_id": "main"}}


# ---------------------------------------------------------------
# Terminal chat (only runs when this file is executed directly)
# ---------------------------------------------------------------
if __name__ == "__main__":
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        result = graph.invoke({"messages": [("user", user_input)]}, CONFIG)

        # If the graph paused to ask for confirmation, ask and resume
        while result.get("__interrupt__"):
            question = result["__interrupt__"][0].value
            answer = input("Bot: " + question + " ")
            result = graph.invoke(Command(resume=answer), CONFIG)

        print("Bot:", result["messages"][-1].content)