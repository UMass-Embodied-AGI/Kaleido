# 8 x B200 (180 GB): as b200x4.sh with twice the servers.
SERVERS_gen="gemma_tool:0:.44 gemma_base:0:.44 gemma_tool:1:.44 gemma_base:1:.44 gemma_tool:2:.44 gemma_base:2:.44 gemma_tool:3:.44 gemma_base:3:.44 gemma_tool:4:.44 gemma_base:4:.44 gemma_tool:5:.44 gemma_base:5:.44 gemma_tool:6:.44 gemma_base:6:.44 gemma_tool:7:.44 gemma_base:7:.40"
SERVERS_score="jury_gptoss20:0:.25 jury_qwen9:0:.35 jury_llama8:0:.25 judge27b:1:.85"
SERVERS_label="lab_llama:0:.25 lab_qwen14:0:.35 lab_r1:0:.25 lab_llama:1:.25 lab_qwen14:1:.35 lab_r1:1:.25 lab_llama:2:.25 lab_qwen14:2:.35 lab_r1:2:.25"
EMB_GPU=7; BENCH_GPU=3
