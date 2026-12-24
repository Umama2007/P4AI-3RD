"""One-command helper to deploy the FastAPI Docker app to Hugging Face Spaces
and configure Databricks Space Secrets from environment variables.

Usage:
    # Ensure HF_TOKEN and DATABRICKS_* are set in environment (or local gitignored .env)
    python scripts/deploy_hf_space.py --space-name road-damage-classifier
"""

from __future__ import annotations

import argparse
import io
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

HF_SPACE_FRONTMATTER = """---
title: Road Damage Classifier
emoji: 🛣️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
---

"""


def deploy_space(space_name: str) -> tuple[str, str]:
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

    print(f"Creating/updating public Docker Space: {repo_id}", flush=True)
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
            print(f"  Configured Space secret from environment variable: {key}", flush=True)

    print("Uploading application source files to Hugging Face Space...", flush=True)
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
            "__pycache__/*",
            "*/__pycache__/*",
            ".pytest_cache/*",
            "README.md",
        ],
    )

    # Upload README.md with required Hugging Face Docker SDK frontmatter
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    if not readme_text.startswith("---\n"):
        readme_text = HF_SPACE_FRONTMATTER + readme_text
    api.upload_file(
        path_or_fileobj=io.BytesIO(readme_text.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="space",
    )

    # Upload final downloaded weights & run metadata to Space LFS so container boots instantly
    best_pt = PROJECT_ROOT / "outputs" / "final_model" / "best_model.pt"
    run_info = PROJECT_ROOT / "outputs" / "metrics" / "final_run_info.json"
    if run_info.exists():
        api.upload_file(
            path_or_fileobj=str(run_info),
            path_in_repo="outputs/metrics/final_run_info.json",
            repo_id=repo_id,
            repo_type="space",
        )
    if best_pt.exists() and best_pt.stat().st_size > 0:
        print("Uploading best_model.pt to Space LFS for instant container startup...", flush=True)
        api.upload_file(
            path_or_fileobj=str(best_pt),
            path_in_repo="outputs/final_model/best_model.pt",
            repo_id=repo_id,
            repo_type="space",
        )

    live_url = f"https://{username.lower()}-{space_name.lower().replace('_', '-')}.hf.space"
    space_page = f"https://huggingface.co/spaces/{repo_id}"
    print("\nDeployment triggered!", flush=True)
    print(f"  Space page : {space_page}", flush=True)
    print(f"  Public URL : {live_url}", flush=True)
    return space_page, live_url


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
