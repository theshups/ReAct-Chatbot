"""
install.py
Run this once before starting the app to install all dependencies.
Usage:  python install.py
"""
import subprocess, sys

packages = [
    "streamlit",
    "langchain",
    "langchain-community",
    "langchain-openai",
    "langchain-text-splitters",
    "langgraph",
    "langgraph-checkpoint-sqlite",
    "langsmith",
    "faiss-cpu",
    "sentence-transformers",
    "pypdf",
    "python-dotenv",
    "pyngrok",
    "bs4",
    "lxml",
    "feedparser",
    "duckduckgo_search",
    "requests",
]

subprocess.check_call([sys.executable, "-m", "pip", "install"] + packages)
print("\n✅ All packages installed.")
