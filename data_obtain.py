"""
Script to fetch model metadata and configuration from the Hugging Face Hub.

This script reads a list of model IDs from a text file, iterates through them,
and fetches information using the Hugging Face API. The collected data, including
details from the model's config.json, is saved progressively to a CSV file.
"""

import os
import json
import time
import warnings
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================

# --- File Paths ---
MODELS_LIST_FILE = 'models_list.txt'
OUTPUT_CSV_FILE = 'model_info.csv'

# --- API & Script Behavior ---
# For security, it's best to set your Hugging Face token as an environment variable.
# Example (in your terminal): export HF_TOKEN='your_hf_token_here'
HF_TOKEN = os.getenv('HF_TOKEN')
SAVE_INTERVAL = 100  # Save progress every 100 models
REQUEST_DELAY = 0.5  # Seconds to wait between requests to avoid rate limiting

# --- Field Mapping ---
# Maps desired field names to possible keys in the model's config.json
FIELD_MAPPING = {
    "act": ["hidden_act", "activation_function", "feed_forward_proj", "hidden_activation"],
    "d_model": ["hidden_size", "n_embd", "d_model", "n_embed", "dim"],
    "d_ffn": ["intermediate_size", "n_inner", "d_ff", "ffn_dim", "ffn_hidden_size", "ff_intermediate_size"],
    "heads": ["num_attention_heads", "n_head", "num_heads", "n_heads", "num_head", "n_attention_heads"],
    "layers": ["num_hidden_layers", "n_layer", "num_layers", "n_layers", "num_layer", "n_hidden_layers"],
    "kv_heads": ["num_key_value_heads", "multi_query_group_num", "num_kv_heads", "n_kv_heads", "n_key_value_heads"],
    "vocab_size": ["vocab_size", "padded_vocab_size", "vocab_size_with_padding"],
    "pos": ["max_position_embeddings", "n_positions"],
    "n_exp": ["num_experts", "num_local_experts", "n_experts", "n_local_experts"],
    "selected_exp": ["num_experts_per_tok", "moe_top_k", "n_experts_per_tok"],
    "shared_exp": ["num_shared_experts", "n_shared_experts"],
    "dtype": ["torch_dtype"],
    "model_type": ["model_type"]
}

# --- Suppress Warnings ---
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_PROGRESS"] = "1"


# ==============================================================================
# 2. CORE FUNCTIONS
# ==============================================================================

def extract_model_info(model_id: str, hf_api: HfApi) -> dict:
    """
    Fetches and extracts relevant information for a single model from the Hugging Face Hub.

    Args:
        model_id: The ID of the model (e.g., 'meta-llama/Llama-2-7b-chat-hf').
        hf_api: An authenticated HfApi client instance.

    Returns:
        A dictionary containing the extracted model information.
    """
    try:
        # Get general model metadata from the API
        model_info = hf_api.model_info(model_id)

        # Extract basic attributes
        created_at = getattr(model_info, 'created_at', None)
        formatted_date = created_at.strftime('%m/%d/%Y') if created_at else None
        
        # Extract safetensors total size and convert from bytes to gigabytes
        safetensors_info = getattr(model_info, 'safetensors', {})
        total_size_bytes = safetensors_info.get('total') if isinstance(safetensors_info, dict) else None
        size_gb = round(total_size_bytes / 1e9, 1) if total_size_bytes else None

        # Download and load the configuration file (config.json)
        config = {}
        try:
            config_path = hf_hub_download(repo_id=model_id, filename="config.json", token=HF_TOKEN)
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception:
            # Fallback to params.json if config.json is not found
            try:
                config_path = hf_hub_download(repo_id=model_id, filename="params.json", token=HF_TOKEN)
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
            except Exception:
                pass  # Config remains empty if neither file is found

        # Dynamically extract fields from config using the mapping
        extracted_fields = {}
        for field, keys in FIELD_MAPPING.items():
            extracted_fields[field] = next((config.get(key) for key in keys if key in config), None)

        # Compile all information into a single dictionary
        return {
            "model": model_id,
            "date": formatted_date,
            "gated": getattr(model_info, 'gated', None),
            "disabled": getattr(model_info, 'disabled', None),
            "base_model": getattr(model_info, 'base_model', None),
            "tags_str": ', '.join(getattr(model_info, 'tags', [])),
            "size": size_gb,
            **extracted_fields
        }

    except Exception as e:
        # Log the error and return a dictionary with empty values for graceful failure
        print(f"Error: Could not process model {model_id}. Reason: {str(e)}")
        return {
            "model": model_id,
            "date": None,
            "gated": None,
            "disabled": None,
            "base_model": None,
            "tags_str": None,
            "size": None,
            **{key: None for key in FIELD_MAPPING.keys()}
        }

# ==============================================================================
# 3. MAIN EXECUTION
# ==============================================================================

def main():
    """
    Main function to run the data fetching and saving process.
    """
    if not HF_TOKEN:
        print("Warning: Hugging Face token not found in environment variable 'HF_TOKEN'.")
        print("Authenticated requests are recommended to avoid rate limits.")

    api = HfApi(token=HF_TOKEN)

    # Read the list of model IDs from the input file
    try:
        with open(MODELS_LIST_FILE, 'r') as f:
            model_ids = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: The input file '{MODELS_LIST_FILE}' was not found.")
        return

    all_model_info = []
    processed_count = 0

    # Iterate through model IDs with a progress bar
    for model_id in tqdm(model_ids, desc="Processing Models", unit="model"):
        info = extract_model_info(model_id, api)
        all_model_info.append(info)
        processed_count += 1
        time.sleep(REQUEST_DELAY)

        # Periodically save the collected data to the CSV file
        if processed_count % SAVE_INTERVAL == 0:
            df_batch = pd.DataFrame(all_model_info)
            # Use append mode and write header only if the file doesn't exist
            df_batch.to_csv(OUTPUT_CSV_FILE, mode='a', header=not os.path.exists(OUTPUT_CSV_FILE), index=False)
            print(f"Saved a batch of {len(all_model_info)} models. Total saved: {processed_count}.")
            all_model_info = []  # Clear the list for the next batch

    # Save any remaining model information after the loop finishes
    if all_model_info:
        df_remaining = pd.DataFrame(all_model_info)
        df_remaining.to_csv(OUTPUT_CSV_FILE, mode='a', header=not os.path.exists(OUTPUT_CSV_FILE), index=False)
        print(f"Saved the final batch of {len(all_model_info)} models.")

    print(f"\nProcessing complete. A total of {processed_count} models were processed.")
    print(f"Data saved to '{OUTPUT_CSV_FILE}'.")


if __name__ == "__main__":
    main()