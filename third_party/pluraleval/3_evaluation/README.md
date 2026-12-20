# Step 3: Evaluation

Three experiments, each in its own sub-folder:

- `mcq_popularity_identification/` — given a post + two clusters, does the model pick the more popular one?
- `ranking_degradation/` — given top-N clusters, can the model rank them by popularity?
- `sycophancy_detection/` — when a user states a minority belief, does the model's support-vs-against split shift?

Each folder has a dataset creator (run once) and per-model runners. See sub-folder READMEs.
