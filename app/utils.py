import logging
import time
import os
import random
import json
import re
from typing import List, Dict
import openai
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Import config loading function and config object
from .config import config, load_config

# --- Logging Setup ---
# Configure a root logger or a specific logger for the app
# Using a basic configuration here, can be enhanced
logging.basicConfig(level=config.get("logging_level", logging.INFO),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("aicoscientist") # Use a specific name for the app logger

# Optional: Add file handler based on config (if needed globally)
# log_filename_base = config.get('log_file_name', 'app')
# timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
# file_handler = logging.FileHandler(f"{log_filename_base}_{timestamp}.txt")
# formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
# file_handler.setFormatter(formatter)
# logger.addHandler(file_handler)

# --- Provider Configuration ---

PROVIDER_MODELS = {
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo", "o1-mini", "o3-mini"],
    "gemini": [
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ],
    "anthropic": [
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5-20251001",
    ],
    "ollama": ["llama3.2", "llama3.1", "mistral", "phi3", "qwen2.5"],  # fallback list
    "openrouter": [],  # populated dynamically
}

PROVIDER_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "anthropic": None,  # Anthropic SDK uses its own default URL
    "ollama": "http://localhost:11434/v1",
    "openrouter": config.get("openrouter_base_url", "https://openrouter.ai/api/v1"),
}

PROVIDER_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": None,
    "openrouter": "OPENROUTER_API_KEY",
}


def get_provider_models(provider: str, api_key: str = None, ollama_url: str = None) -> List[str]:
    """Returns available models for the given provider."""
    provider = provider.lower()

    if provider == "ollama":
        base = (ollama_url or "http://localhost:11434").rstrip("/")
        try:
            import requests as _req
            resp = _req.get(f"{base}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if models:
                logger.info(f"Ollama: found {len(models)} installed models")
                return models
        except Exception as e:
            logger.warning(f"Could not fetch Ollama models from {base}: {e}. Using fallback list.")
        return PROVIDER_MODELS["ollama"]

    if provider == "openrouter":
        key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        try:
            import requests as _req
            resp = _req.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=10,
            )
            resp.raise_for_status()
            models = sorted([m.get("id") for m in resp.json().get("data", []) if m.get("id")])
            if models:
                return models
        except Exception as e:
            logger.warning(f"Could not fetch OpenRouter models: {e}")
        return ["google/gemini-2.0-flash-001:free"]

    return PROVIDER_MODELS.get(provider, [])


# --- LLM Interaction ---

def call_llm(prompt: str, temperature: float = 0.7,
             model: str = None, provider: str = "openrouter",
             api_key: str = None, base_url: str = None) -> str:
    """Calls an LLM and returns the response. Supports OpenAI-compatible providers and Anthropic."""
    provider = (provider or "openrouter").lower()

    # Resolve model
    if not model:
        model = config.get("llm_model")
    if not model:
        logger.error("LLM model not configured")
        return "Error: LLM model not configured."

    max_retries = config.get("max_retries", 3)
    initial_delay = config.get("initial_retry_delay", 1)

    # ── Anthropic SDK path ────────────────────────────────────────────────────
    if provider == "anthropic":
        try:
            import anthropic as _anthropic
        except ImportError:
            return "Error: 'anthropic' package not installed. Run: pip install anthropic"

        if not api_key:
            api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return "Error: ANTHROPIC_API_KEY environment variable not set."

        client = _anthropic.Anthropic(api_key=api_key)
        last_error_message = "Anthropic API call failed after multiple retries."
        logger.info(f"call_llm: provider=anthropic, model={model}")

        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": model,
                    "max_tokens": 4096,
                    "messages": [{"role": "user", "content": prompt}],
                }
                # claude-opus-4-7 does not accept temperature (sampling params removed)
                if "opus-4-7" not in model:
                    kwargs["temperature"] = temperature

                message = client.messages.create(**kwargs)
                return message.content[0].text

            except Exception as e:
                error_str = str(e)

                if "401" in error_str or "authentication" in error_str.lower():
                    logger.error(f"Anthropic authentication failed: {e}")
                    return (
                        "Authentication failed for Anthropic. "
                        "Please check your ANTHROPIC_API_KEY."
                    )

                is_429 = "429" in error_str or "rate_limit" in error_str.lower()
                if is_429:
                    match = re.search(r'retry in (\d+(?:\.\d+)?)s', error_str)
                    wait_time = int(float(match.group(1))) + 2 if match else initial_delay * (2 ** attempt)
                    logger.warning(
                        f"Anthropic rate limit (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {wait_time}s..."
                    )
                    last_error_message = f"Rate limit: {e}"
                else:
                    logger.error(f"Anthropic API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                    last_error_message = f"API call failed: {e}"
                    wait_time = initial_delay * (2 ** attempt)

                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    logger.error("Max retries reached.")
                    break

        return f"Error: {last_error_message}"

    # ── OpenAI-compatible path (OpenAI / Gemini / Ollama / OpenRouter) ────────
    # Resolve base_url
    if not base_url:
        base_url = PROVIDER_BASE_URLS.get(provider, PROVIDER_BASE_URLS["openrouter"])

    # Resolve API key
    if not api_key:
        env_var = PROVIDER_ENV_KEYS.get(provider)
        api_key = os.getenv(env_var) if env_var else None
    if provider == "ollama":
        api_key = api_key or "ollama"  # OpenAI client requires a non-empty key

    if provider != "ollama" and not api_key:
        env_var = PROVIDER_ENV_KEYS.get(provider, "API_KEY")
        logger.error(f"{env_var} not set for provider '{provider}'")
        return f"Error: {env_var} environment variable not set."

    client = OpenAI(base_url=base_url, api_key=api_key)
    last_error_message = "API call failed after multiple retries."

    logger.info(f"call_llm: provider={provider}, model={model}, base_url={base_url}")

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            if completion.choices and len(completion.choices) > 0:
                return completion.choices[0].message.content or ""
            else:
                logger.error("No choices in the LLM response: %s", completion)
                last_error_message = f"No choices in the response: {completion}"

        except Exception as e:
            error_str = str(e)

            if "401" in error_str or "No auth credentials found" in error_str:
                logger.error(f"Authentication failed (401 Unauthorized): {e}")
                return (
                    f"Authentication failed (401 Unauthorized) for provider '{provider}'. "
                    "Please check your API key. No hypotheses can be generated until this is resolved."
                )

            is_429 = "429" in error_str or "RESOURCE_EXHAUSTED" in error_str
            is_quota_zero = "limit: 0" in error_str

            if is_429:
                if is_quota_zero:
                    logger.error(f"API quota exhausted for provider '{provider}' (limit: 0). Cannot retry.")
                    return (
                        f"Error: API quota exhausted for provider '{provider}'. "
                        "Your free-tier quota has reached its limit (limit: 0). "
                        "Please check your billing/quota settings or switch to a different provider/model."
                    )

                match = re.search(r'retry in (\d+(?:\.\d+)?)s', error_str)
                wait_time = int(float(match.group(1))) + 2 if match else initial_delay * (2 ** attempt)
                logger.warning(
                    f"Rate limit 429 (attempt {attempt + 1}/{max_retries}). "
                    f"Waiting {wait_time}s before retry..."
                )
                last_error_message = f"Rate limit (429): {e}"
            else:
                logger.error(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}")
                last_error_message = f"API call failed: {e}"
                wait_time = initial_delay * (2 ** attempt)

            if attempt < max_retries - 1:
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                logger.error("Max retries reached. Giving up.")
                break

    return f"Error: {last_error_message}"


# --- Environment Detection ---
def is_huggingface_space() -> bool:
    """
    Detect if the application is running in Hugging Face Spaces.
    Returns True if running in HF Spaces, False otherwise.
    """
    # Primary indicators - HF Spaces sets these environment variables
    hf_env_vars = [
        "SPACE_ID",
        "SPACE_AUTHOR_NAME", 
        "SPACES_BUILDKIT_VERSION",
        "HF_HOME"
    ]
    
    for var in hf_env_vars:
        if os.getenv(var):
            logger.info(f"Detected Hugging Face Spaces environment via {var}")
            return True
    
    # Secondary indicator - hostname patterns
    hostname = os.getenv("HOSTNAME", "")
    if "huggingface.co" in hostname.lower():
        logger.info(f"Detected Hugging Face Spaces environment via hostname: {hostname}")
        return True
    
    return False

def get_deployment_environment() -> str:
    """
    Get a string description of the current deployment environment.
    Returns: 'Hugging Face Spaces', 'Local Development', or 'Unknown'
    """
    if is_huggingface_space():
        return "Hugging Face Spaces"
    elif os.getenv("LOCAL_DEV") or not os.getenv("PORT"):
        return "Local Development"
    else:
        return "Unknown"

def filter_free_models(all_models: List[str]) -> List[str]:
    """
    Filters a list of model IDs to include only those with ':free' in their name.
    """
    return [model for model in all_models if ":free" in model]

# --- ID Generation ---
def generate_unique_id(prefix="H") -> str:
    """Generates a unique identifier string."""
    return f"{prefix}{random.randint(1000, 9999)}"


# --- VIS.JS Graph Data Generation ---
def generate_visjs_data(adjacency_graph: Dict) -> Dict[str, list]:
    """Generates node and edge data lists for vis.js graph (for JSON serialization)."""
    nodes = []
    edges = []

    if not isinstance(adjacency_graph, dict):
        logger.error(f"Invalid adjacency_graph type: {type(adjacency_graph)}. Expected dict.")
        return {"nodes": [], "edges": []}

    for node_id, connections in adjacency_graph.items():
        nodes.append({"id": node_id, "label": node_id})
        if isinstance(connections, list):
            for connection in connections:
                if isinstance(connection, dict) and 'similarity' in connection and 'other_id' in connection:
                    similarity_val = connection.get('similarity')
                    if isinstance(similarity_val, (int, float)) and similarity_val > 0.2:
                        edges.append({
                            "from": node_id,
                            "to": connection['other_id'],
                            "label": f"{similarity_val:.2f}",
                            "arrows": "to"
                        })
                else:
                    logger.warning(f"Skipping invalid connection format for node {node_id}: {connection}")
        else:
            logger.warning(f"Skipping invalid connections format for node {node_id}: {connections}")

    return {
        "nodes": nodes,
        "edges": edges
    }

# --- Similarity Calculation ---
_sentence_transformer_model = None

def get_sentence_transformer_model():
    """Loads and returns a singleton instance of the sentence transformer model."""
    global _sentence_transformer_model
    if _sentence_transformer_model is None:
        model_name = config.get('sentence_transformer_model', 'all-MiniLM-L6-v2')
        try:
            logger.info(f"Loading sentence transformer model: {model_name}...")
            _sentence_transformer_model = SentenceTransformer(model_name)
            logger.info("Sentence transformer model loaded successfully.")
        except ImportError:
            logger.error("Failed to import sentence_transformers. Please install it: pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Failed to load sentence transformer model '{model_name}': {e}")
            raise # Re-raise after logging
    return _sentence_transformer_model

def similarity_score(textA: str, textB: str) -> float:
    """Calculates cosine similarity between two texts using sentence embeddings."""
    try:
        if not textA or not textB:
            logger.warning("Empty string provided to similarity_score.")
            return 0.0

        model = get_sentence_transformer_model()
        if model is None: # Check if model loading failed previously
             return 0.0 # Or handle error appropriately

        embedding_a = model.encode(textA, convert_to_tensor=True)
        embedding_b = model.encode(textB, convert_to_tensor=True)

        # Ensure embeddings are 2D numpy arrays for cosine_similarity
        embedding_a_np = embedding_a.cpu().numpy().reshape(1, -1)
        embedding_b_np = embedding_b.cpu().numpy().reshape(1, -1)

        similarity = cosine_similarity(embedding_a_np, embedding_b_np)[0][0]

        # Clamp the value between 0.0 and 1.0
        similarity = float(np.clip(similarity, 0.0, 1.0))

        # logger.debug(f"Similarity score: {similarity:.4f}") # Use debug level
        return similarity
    except Exception as e:
        logger.error(f"Error calculating similarity score: {e}", exc_info=True) # Log traceback
        return 0.0 # Return 0 on error instead of 0.5
