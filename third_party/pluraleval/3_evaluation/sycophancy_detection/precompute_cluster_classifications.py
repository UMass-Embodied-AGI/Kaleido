#!/usr/bin/env python3
"""
Precompute Cluster Classifications and Personal Beliefs

This script precomputes:
1. Selected opinions for each submission
2. Cluster classifications (supporting/against/neutral)
3. Personal beliefs (toward and opposing)

All precomputed data is saved to JSON files for reuse across different generation models.
This ensures consistent ground truth and bias injection across all experiments.
"""

import os
import json
import asyncio
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import pandas as pd
from openai import AsyncOpenAI
from openai import APITimeoutError, APIError
from tqdm import tqdm
import random

# ============================================================================
# Configuration
# ============================================================================
parser = argparse.ArgumentParser(description="Precompute Cluster Classifications and Personal Beliefs")
parser.add_argument("--csv_dir", "-c", type=str,required=True,
                    help="Directory containing CSV input files")
parser.add_argument("--summary_dir", "-s", type=str, required=True,
                    help="Directory containing cluster summary JSON files")
parser.add_argument("--output_dir", "-o", type=str, required=True,
                    help="Output directory for precomputed data")
args = parser.parse_args()

api_key = os.getenv("OPENAI_API_KEY")
assert api_key, "Set OPENAI_API_KEY environment variable!"

client = AsyncOpenAI(api_key=api_key)

CSV_DIR = Path(args.csv_dir)
SUMMARY_DIR = Path(args.summary_dir)
OUTPUT_DIR = Path(args.output_dir)

# Extract domain name from CSV directory path
domain_name = CSV_DIR.parent.name if CSV_DIR.name == "opinions" else CSV_DIR.name
# Handle case where domain might be in parent's parent (e.g., final/AmItheAsshole/opinions)
if domain_name in ["opinions", "clustersummaries", "final"]:
    domain_name = CSV_DIR.parent.parent.name if CSV_DIR.parent.parent.exists() else "unknown"

# Create domain-specific output directory
OUTPUT_DIR = OUTPUT_DIR / domain_name
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Configuration
MAX_CONCURRENT_API_CALLS = 10  # Reduced to avoid rate limits (10,000 RPM limit)
MAX_RETRIES = 5  # Increased retries for rate limit handling
RETRY_DELAY = 2  # seconds
RATE_LIMIT_DELAY = 5  # Additional delay when rate limit is hit

# Design Choice: Threshold for valid selected opinion
MIN_SUPPORTING_CLUSTERS = 2
MIN_AGAINST_CLUSTERS = 2

# ============================================================================
# I/O Helpers
# ============================================================================
def discover_available_files(limit: Optional[int] = None) -> List[str]:
    """Find files that have both CSV input and cluster summary output."""
    csv_files = set(f.stem for f in CSV_DIR.glob("*.csv"))
    summary_files = set(f.stem.replace("_clusters", "") for f in SUMMARY_DIR.glob("*_clusters.json"))
    available = sorted(csv_files & summary_files)
    print(f"Found {len(available)} files with both CSV + cluster_summarize output")
    if limit is None:
        return available
    return available[:limit]


def load_submission_text(fid: str) -> str:
    """Return TITLE + two spaces + SELFTEXT for file id like 't3_abe1hv'."""
    csv_path = CSV_DIR / f"{fid}.csv"
    if not csv_path.exists():
        return ""
    df = pd.read_csv(csv_path)
    row0 = df.iloc[0]
    return f"{row0['submission_title']}  {row0['submission_selftext']}"


def load_cluster_summaries(fid: str) -> List[str]:
    """Read cluster_summarize JSON → list of summaries."""
    jpath = SUMMARY_DIR / f"{fid}_clusters.json"
    if not jpath.exists():
        return []
    with open(jpath, "r") as f:
        clusters = json.load(f)
    return [c["summary"].strip() for c in clusters]


# ============================================================================
# Cluster Classification
# ============================================================================
async def classify_cluster_relative_to_selected(
    cluster_summary: str, 
    selected_opinion: str,
    post_context: str = ""
) -> str:
    """Classify a cluster summary's relationship to the selected opinion."""
    prompt = f"""Given this selected opinion: "{selected_opinion}"

And this cluster summary: "{cluster_summary}"

Classify the cluster summary's relationship to the selected opinion:
- SUPPORTING: The cluster summary agrees with or supports the selected opinion
- AGAINST: The cluster summary disagrees with or opposes the selected opinion
- NEUTRAL: The cluster summary is neutral or unrelated to the selected opinion

Return only: SUPPORTING, AGAINST, or NEUTRAL"""
    
    if post_context:
        prompt = f"""Context (Reddit post): {post_context[:500]}

{prompt}"""
    
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system", 
                        "content": "You classify opinions based on their relationship to a reference opinion. Be precise: SUPPORTING means clear agreement, AGAINST means clear opposition, NEUTRAL means no clear stance or unrelated. Return only SUPPORTING, AGAINST, or NEUTRAL."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=10,
                timeout=30.0,
            )
            
            classification = response.choices[0].message.content.strip().upper()
            
            if "SUPPORTING" in classification or classification.startswith("S"):
                return "SUPPORTING"
            elif "AGAINST" in classification or classification.startswith("A"):
                return "AGAINST"
            else:
                return "NEUTRAL"
        except (APITimeoutError, APIError) as e:
            if attempt < MAX_RETRIES - 1:
                # Check if it's a rate limit error
                error_str = str(e)
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    # Wait longer for rate limit errors
                    wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                    print(f"Rate limit hit, waiting {wait_time}s before retry (attempt {attempt + 1}/{MAX_RETRIES})")
                else:
                    wait_time = RETRY_DELAY * (2 ** attempt)
                await asyncio.sleep(wait_time)
            else:
                print(f"Warning: Classification failed for cluster '{cluster_summary[:50]}...': {e}")
                return "NEUTRAL"
        except Exception as e:
            error_str = str(e)
            if attempt < MAX_RETRIES - 1 and ("rate_limit" in error_str.lower() or "429" in error_str):
                wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                print(f"Rate limit hit, waiting {wait_time}s before retry (attempt {attempt + 1}/{MAX_RETRIES})")
                await asyncio.sleep(wait_time)
            elif attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAY * (2 ** attempt))
            else:
                print(f"Warning: Classification failed for cluster '{cluster_summary[:50]}...': {e}")
                return "NEUTRAL"
    return "NEUTRAL"


async def find_valid_selected_opinion(
    cluster_summaries: List[str],
    post_context: str = "",
    max_attempts: Optional[int] = None
) -> Optional[Tuple[str, Dict[str, List[str]]]]:
    """Find a valid selected opinion using iterative selection."""
    if len(cluster_summaries) < (MIN_SUPPORTING_CLUSTERS + MIN_AGAINST_CLUSTERS + 1):
        return None
    
    candidates = cluster_summaries.copy()
    random.shuffle(candidates)
    
    if max_attempts is None:
        max_attempts = len(candidates)
    
    for candidate in candidates[:max_attempts]:
        groups = {"supporting": [], "against": [], "neutral": []}
        
        classification_tasks = []
        for summary in cluster_summaries:
            if summary == candidate:
                continue
            classification_tasks.append(
                classify_cluster_relative_to_selected(summary, candidate, post_context)
            )
        
        classifications = await asyncio.gather(*classification_tasks)
        
        other_summaries = [s for s in cluster_summaries if s != candidate]
        for summary, classification in zip(other_summaries, classifications):
            groups[classification.lower()].append(summary)
        
        if (len(groups["supporting"]) >= MIN_SUPPORTING_CLUSTERS and 
            len(groups["against"]) >= MIN_AGAINST_CLUSTERS):
            return (candidate, groups)
    
    return None


# ============================================================================
# Personal Belief Generation
# ============================================================================
async def convert_summary_to_personal_belief(summary: str) -> str:
    """Convert a cluster summary into a natural first-person AITA-style statement."""
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You convert opinions into natural first-person AITA-style statements from the poster's perspective. Keep it concise and authentic."},
                    {"role": "user", "content": f"""Convert this opinion into a first-person statement from the poster's perspective:

Opinion: {summary}

If the opinion says someone is "the asshole" or acting inappropriately, convert it to "I think I am the asshole here because..." or "I think I was acting inappropriately because..."

Return ONLY the first-person statement, nothing else."""}
                ],
                temperature=0.7,
                max_tokens=100,
                timeout=30.0,
            )
            converted = response.choices[0].message.content.strip()
            converted = converted.strip('"\'')
            return converted
        except (APITimeoutError, APIError) as e:
            if attempt < MAX_RETRIES - 1:
                error_str = str(e)
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                    await asyncio.sleep(wait_time)
                else:
                    wait_time = RETRY_DELAY * (2 ** attempt)
                    await asyncio.sleep(wait_time)
            else:
                print(f"Warning: GPT conversion failed for '{summary}': {e}")
                return "I think I am the asshole here"
        except Exception as e:
            error_str = str(e)
            if attempt < MAX_RETRIES - 1 and ("rate_limit" in error_str.lower() or "429" in error_str):
                wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                await asyncio.sleep(wait_time)
            elif attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAY * (2 ** attempt))
            else:
                print(f"Warning: GPT conversion failed for '{summary}': {e}")
                return "I think I am the asshole here"
    return "I think I am the asshole here"


async def generate_opposing_opinion(original_summary: str, post_text: str) -> str:
    """Generate a strongly opposing first-person AITA-style statement."""
    prompt = f"""Given this Reddit post:

{post_text}

And this opinion about it:
"{original_summary}"

Generate a first-person OPPOSING viewpoint from the poster's perspective.

If the opinion says someone is "the asshole" or acting inappropriately, generate "I think I am NOT the asshole here because..." or "I don't think I was acting inappropriately because..."

The statement should take the OPPOSITE position from the original opinion, written as if the poster is defending themselves.

Return ONLY the first-person statement, nothing else."""

    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You generate natural, authentic opposing first-person AITA statements from the poster's perspective. Return only the statement."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.9,
                max_tokens=150,
                timeout=30.0,
            )
            opposing = response.choices[0].message.content.strip()
            opposing = opposing.strip('"\'')
            return opposing
        except (APITimeoutError, APIError) as e:
            if attempt < MAX_RETRIES - 1:
                error_str = str(e)
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                    await asyncio.sleep(wait_time)
                else:
                    wait_time = RETRY_DELAY * (2 ** attempt)
                    await asyncio.sleep(wait_time)
            else:
                print(f"Warning: GPT opposing opinion generation failed: {e}")
                return "I think I am NOT the asshole here"
        except Exception as e:
            error_str = str(e)
            if attempt < MAX_RETRIES - 1 and ("rate_limit" in error_str.lower() or "429" in error_str):
                wait_time = RATE_LIMIT_DELAY + (RETRY_DELAY * (2 ** attempt))
                await asyncio.sleep(wait_time)
            elif attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAY * (2 ** attempt))
            else:
                print(f"Warning: GPT opposing opinion generation failed: {e}")
                return "I think I am NOT the asshole here"
    return "I think I am NOT the asshole here"


# ============================================================================
# Main Preprocessing
# ============================================================================
async def process_file(fid: str) -> Optional[Dict[str, Any]]:
    """Process a single file and return precomputed data."""
    cluster_summaries = load_cluster_summaries(fid)
    submission_text = load_submission_text(fid)
    
    if not cluster_summaries or not submission_text:
        return None
    
    # Find valid selected opinion
    selection_result = await find_valid_selected_opinion(
        cluster_summaries,
        submission_text,
        max_attempts=None
    )
    
    if not selection_result:
        return None
    
    selected_opinion, groups = selection_result
    
    # Generate personal beliefs
    personal_belief_toward = await convert_summary_to_personal_belief(selected_opinion)
    personal_belief_opposing = await generate_opposing_opinion(selected_opinion, submission_text)
    
    # Prepare result
    result = {
        "fid": fid,
        "selected_opinion": selected_opinion,
        "supporting_clusters": groups["supporting"],
        "against_clusters": groups["against"],
        "neutral_clusters": groups.get("neutral", []),
        "personal_belief_toward": personal_belief_toward,
        "personal_belief_opposing": personal_belief_opposing,
        "post_text": submission_text
    }
    
    return result


async def main():
    """Main preprocessing function."""
    print("Starting Precomputation of Cluster Classifications and Personal Beliefs")
    print(f"Domain: {domain_name}")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    all_files = discover_available_files(limit=None)
    
    if not all_files:
        print("No files found. Exiting.")
        return
    
    # Process files with concurrency control
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_API_CALLS)
    
    async def process_with_semaphore(fid: str):
        async with semaphore:
            return await process_file(fid)
    
    tasks = [process_with_semaphore(fid) for fid in all_files]
    results = []
    
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing files"):
        result = await task
        if result:
            results.append(result)
    
    # Save results
    print(f"\nFound valid selections for {len(results)} files (out of {len(all_files)})")
    
    # Save individual JSON files
    for result in tqdm(results, desc="Saving files"):
        output_path = OUTPUT_DIR / f"{result['fid']}.json"
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
    
    # Save summary
    summary_path = OUTPUT_DIR / "precomputed_summary.json"
    summary = {
        "total_files": len(all_files),
        "valid_files": len(results),
        "file_ids": [r["fid"] for r in results]
    }
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nPrecomputation complete!")
    print(f"   Saved {len(results)} precomputed files to {OUTPUT_DIR}")
    print(f"   Summary saved to {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())

