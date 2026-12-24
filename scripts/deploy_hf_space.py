"""One-command helper to deploy the FastAPI Docker app to Hugging Face Spaces
and configure Databricks Space Secrets from environment variables.

Usage:
    # Ensure HF_TOKEN and DATABRICKS_* are set in environment (or local gitignored .env)
    python scripts/deploy_hf_space.py --space-name road-damage-classifier
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_ENV_KEYS = (
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_USER",
    "CATALOG",
    "SCHEMA",
    "VOLUME",
)


def deploy_space(space_name: str) -> str:
    # Populate os.environ from local .env if present; existing env vars take precedence.
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "Environment variable HF_TOKEN is not set. Export HF_TOKEN in your shell "
            "or add it to your local gitignored .env file before deploying."
        )

    api = HfApi(token=hf_token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/{space_name}"

    print(f"Creating/updating public Docker Space: {repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )

    for key in REQUIRED_ENV_KEYS:
        val = os.getenv(key)
        if val:
            api.add_space_secret(repo_id=repo_id, key=key, value=val)
            print(f"  Configured Space secret from environment variable: {key}")

    print("Uploading application source files to Hugging Face Space...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(PROJECT_ROOT),
        ignore_patterns=[
            ".git/*",
            ".git",
            ".venv/*",
            "data/*",
            "outputs/*",
            "mlruns/*",
            ".env",
            ".env.*",
            "*.pt",
            "*.pth",
            "__pycache__/*",
            "*/__pycache__/*",
            ".pytest_cache/*",
        ],
    )

    live_url = f"https://{username.lower()}-{space_name.lower().replace('_', '-')}.hf.space"
    space_page = f"https://huggingface.co/spaces/{repo_id}"
    print("\nDeployment triggered!")
    print(f"  Space page : {space_page}")
    print(f"  Public URL : {live_url}")
    return live_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy FastAPI Docker app to Hugging Face Spaces.")
    parser.add_argument("--space-name", default="road-damage-classifier")
    args = parser.parse_args()
    try:
        deploy_space(args.space_name)
    except Exception as exc:
        print(f"Deployment error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
