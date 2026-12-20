# 4 x B200 (180 GB): the default. gen = every GPU holds one Gemma-4-12B-it (tool calling) and one Gemma-4-12B base server;
# the embedding steps share GPU EMB_GPU (Qwen3-Embedding-0.6B, ~5 GB). score = the bench: the Coverage jury on GPU 0, the 27B clustering
# judge on GPU 1, embeddings / CLIP on GPU 2. label = the three Video2Reaction labelers on GPU 0.
SERVERS_gen="gemma_tool:0:.44 gemma_base:0:.44 gemma_tool:1:.44 gemma_base:1:.44 gemma_tool:2:.44 gemma_base:2:.44 gemma_tool:3:.44 gemma_base:3:.40"
SERVERS_score="jury_gptoss20:0:.25 jury_qwen9:0:.35 jury_llama8:0:.25 judge27b:1:.85"
SERVERS_label="lab_llama:0:.25 lab_qwen14:0:.35 lab_r1:0:.25 lab_llama:1:.25 lab_qwen14:1:.35 lab_r1:1:.25"
EMB_GPU=3; BENCH_GPU=2
