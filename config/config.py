from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

def get_env(key: str, default=None):
    return os.getenv(key, default)
