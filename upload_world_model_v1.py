#!/usr/bin/env python3
"""
TARA Autonomous World Model v1 Remote Synchronizer
Performs direct server-to-server zero-disk duplication ingestion from verified upstream
open-access scientific datasets into the target Hugging Face repository.
"""

import os
import sys
import time
from typing import Dict, List, Optional
from huggingface_hub import HfApi, CommitOperationCopy

TARGET_REPO = "manjukp6/world-model-v1"
REPO_TYPE = "dataset"

# Verified upstream authoritative open repositories
UPSTREAM_SOURCES = {
    "causal_and_logic/clevrer": {
        "repo_id": "zechen-nlp/clevrer",
        "description": "MIT-IBM CLEVRER Causal DAGs and Counterfactual Collision Trajectories"
    },
    "physics_simulation/pdebench": {
        "repo_id": "erbacher/PDEBench-1D",
        "description": "Stuttgart DaRUS PDEBench 1D Navier-Stokes and Burgers Continuum Dynamics"
    },
    "games_simulation/crafter": {
        "repo_id": "giobin/crafter_random_walks_random_inventory",
        "description": "Danijar Hafner Crafter Discrete World Dynamics MDP Trajectories"
    }
}


def log(msg: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)


def check_auth() -> HfApi:
    token = os.environ.get("HF_TOKEN")
    if not token:
        log("ERROR: HF_TOKEN environment variable is missing.")
        sys.exit(1)
    api = HfApi(token=token)
    try:
        user = api.whoami()
        log(f"Authenticated as Hugging Face user: {user.get('name', 'Unknown')}")
    except Exception as e:
        log(f"ERROR: Authentication validation failed: {e}")
        sys.exit(1)
    return api


def gather_operations(api: HfApi) -> List[CommitOperationCopy]:
    log("Scanning remote target repository to avoid redundant operations...")
    try:
        existing_target_files = set(api.list_repo_files(repo_id=TARGET_REPO, repo_type=REPO_TYPE))
        log(f"Existing files in {TARGET_REPO}: {len(existing_target_files)}")
    except Exception as e:
        log(f"Notice: Could not list target repository files ({e}), proceeding with full list.")
        existing_target_files = set()

    operations = []
    for dest_prefix, meta in UPSTREAM_SOURCES.items():
        src_repo = meta["repo_id"]
        desc = meta["description"]
        log(f"Inspecting source: {src_repo} ({desc})...")
        try:
            files = api.list_repo_files(repo_id=src_repo, repo_type=REPO_TYPE)
            eligible_files = [f for f in files if not f.startswith(".git") and not f.startswith(".")]
            
            added_for_source = 0
            for f in eligible_files:
                dest_path = f"{dest_prefix}/{f}"
                if dest_path in existing_target_files:
                    continue
                operations.append(
                    CommitOperationCopy(
                        src_path_in_repo=f,
                        path_in_repo=dest_path,
                        src_repo_id=src_repo,
                        src_repo_type=REPO_TYPE
                    )
                )
                added_for_source += 1

            log(f"  -> Added {added_for_source} pending copy operations for {dest_prefix}")
        except Exception as e:
            log(f"  -> WARNING: Failed to inspect {src_repo}: {e}")

    return operations


def run_pipeline() -> None:
    log("================================================================================")
    log("TARA WORLD MODEL v1: UPSTREAM TO HUGGING FACE DIRECT STREAMING PIPELINE")
    log("================================================================================")
    api = check_auth()

    operations = gather_operations(api)
    total_ops = len(operations)
    log(f"Total new operations staged for commit: {total_ops}")

    if total_ops == 0:
        log("SUCCESS: All datasets are already up to date on Hugging Face. Zero operations required.")
        return

    commit_message = (
        "Canonical World Model v1: Synchronize CLEVRER, PDEBench 1D, and Crafter Dynamics "
        "(Server-to-Server Ingestion)"
    )

    log(f"Executing single unified atomic commit to {TARGET_REPO}...")
    try:
        commit_info = api.create_commit(
            repo_id=TARGET_REPO,
            repo_type=REPO_TYPE,
            operations=operations,
            commit_message=commit_message
        )
        log("================================================================================")
        log("SUCCESSFULLY COMMITTED TO HUGGING FACE HUB!")
        log(f"Commit URL: {commit_info.commit_url}")
        log(f"Files committed: {total_ops}")
        log("================================================================================")
    except Exception as e:
        log(f"COMMIT FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    run_pipeline()
