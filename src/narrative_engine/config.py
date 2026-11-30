from pathlib import Path

DEBUG_MODE = False
GEMINI_MODEL = "gemini-3.8-flash"
MODEL_DIR = Path(__file__).resolve().parents[1] / "LLMs"
MODEL_STATE_PATH = MODEL_DIR.parent / ".narrative_engine_model.json"
N_CTX = 8192
MAX_TOKENS = 2048
