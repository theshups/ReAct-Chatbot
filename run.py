"""
run.py
Convenience script to launch the Streamlit app.
Usage:  python run.py
"""
import subprocess, sys, os

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✅ .env loaded.")
except ImportError:
    print("⚠️  python-dotenv not installed. Run: pip install python-dotenv")

# Check required key
if not os.environ.get("OPENROUTER_API_KEY"):
    print("⚠️  OPENROUTER_API_KEY not set. Add it to your .env file.")

print("🚀 Starting Streamlit app...")
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
