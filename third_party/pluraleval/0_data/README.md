# Step 0: Data

**Download:** [data.zip on Google Drive](https://drive.google.com/file/d/1lUiotUK_Kb03VoSF6WnScB_qjo2tDt6u/view?usp=sharing) (11 MB)

**Input:** None (this step distributes the already-processed Reddit data).

**Output:** A `final/` directory at the repo root containing three domain sub-folders. Each has:
- `opinions/*.csv` — step-1 outputs, one per Reddit submission.
- `clustersummaries/*_clusters.json` — step-2 outputs.

File counts:
| Domain | opinions/ | clustersummaries/ |
|---|---|---|
| AmItheAsshole | 500 | 500 |
| AskEconomics | 500 | 497 |
| PoliticalDiscussion | 212 | 212 |

**How to run:**
```bash
# After downloading data.zip from the link above:
unzip data.zip -d <repo_root>
# Produces <repo_root>/final/{AmItheAsshole,AskEconomics,PoliticalDiscussion}/{opinions,clustersummaries}/
```

Then pass `--csv_base_dir <repo_root>/final` to downstream scripts (step 2 and step 3 dataset creators).

**What's in each opinion CSV:** every row carries the full submission + comment text, so the raw Reddit content is recoverable from `opinions/` alone (no author / timestamp fields). Columns:

| Column | Content |
|---|---|
| `submission_id` | Reddit submission ID (e.g. `t3_abc123`) |
| `submission_title` | post title |
| `submission_selftext` | post body |
| `comment_id` | comment ID |
| `comment_body` | full comment text |
| `comment_score` | upvote count |
| `opinion` | one extracted opinion snippet (multiple rows per comment if a comment expresses multiple opinions) |

**Want raw data to re-run step 1?** Each opinion CSV repeats the same `submission_id` / `submission_title` / `submission_selftext` on every row, and `comment_id`s are unique across rows — so you can deduplicate to rebuild your own `submissions.csv` + `comments.csv` and feed them back into `opinion_generate_csv.py`.

**Use:** Provides the opinion CSVs and cluster JSONs required by step 2 (clustering, if re-running) and all three step-3 evaluation experiments. Raw `submissions.csv` / `comments.csv` and the Pushshift dumps are **not** redistributed — the per-row columns above contain the full post + comment text needed to reproduce every experiment in the paper from clustering onward.
