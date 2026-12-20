<div align="center">

<h1>Hearing the Crowd Before It Speaks:<br>Open-Ended Social Response Generation from Videos</h1>

<a href="https://umass-embodied-agi.github.io/Kaleido/"><img src="https://img.shields.io/badge/Project-Page-8A2BE2?logo=googlechrome&logoColor=white" alt="Project Page"></a>
<a href="https://github.com/UMass-Embodied-AGI/Kaleido"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub Code"></a>
<a href="https://arxiv.org/abs/2612.33521"><img src="https://img.shields.io/badge/arXiv-2612.33521-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-6CA036" alt="License Apache 2.0"></a>

<p>
Ruiqi Yang<sup>1</sup> · Qinhong Zhou<sup>1†</sup> · Fnu Mayank<sup>1</sup> · Xing Jing<sup>2</sup><br>
Jiaben Chen<sup>1</sup> · Zeyuan Yang<sup>1</sup> · Jianbo Shi<sup>3</sup> · Chuang Gan<sup>1✉</sup><br>
<sup>1</sup>&nbsp;University of Massachusetts Amherst &nbsp; <sup>2</sup>&nbsp;Phillips Academy Andover &nbsp; <sup>3</sup>&nbsp;University of Pennsylvania<br>
<sub><sup>†</sup>&nbsp;project lead &nbsp; <sup>✉</sup>&nbsp;corresponding author</sub>
</p>

</div>

## Overview

![Overview](assets/teaser.png)

Given an unpublished video, **open-ended social response generation** synthesizes the comment section its audience would write.
The core challenge is perspective discovery: viewers do not only take different stances on one question, they often read the same video as
different questions, depending on which details they attend to and how they interpret them.

We propose **Kaleido**, a training-free framework that makes these perspectives explicit before any comment is written. An agent drafts what
viewers may focus on from the video, then we grow this list into a *perspective map* with the key points of independently sampled base-model
comments. The map then drives a population simulation in which writers post and readers like comments, with writing conditioned on real
comments retrieved from other videos.

We also build **OpenSocial-Bench**, 1,000 videos from TikTok, Instagram and YouTube with 179K real comments, which scores a simulated section
against real comments (ED, MAUVE, Style, Coverage) and against the video (R-Prec Gap, CLIPScore Gap).

## Method

![Method](assets/method.png)

- **Stage I, perspective map induction** (`kaleido/s1/`). The agent watches the video and lists the foci viewers may comment on, with tools to
  rewatch a clip and to look up terms as of the posting day. The base model samples five independent batches of comments; key point analysis
  turns each batch into readings with counts, which grow the map batch by batch while the agent adds new foci. A facility-location selection
  keeps the readings that become viewer groups.
- **Stage II, population simulation** (`kaleido/s2/`). Each selected reading is a viewer group sized by its count. Over six arrival bins,
  writers (the base model on a page of retrieved real comments) post, and readers (the instruction model) like comments and decide whether to
  post. The 20 most-liked comments form the section.

## Results

We compare Kaleido with closed models, an audience-agent system and the same backbone prompted directly (Direct Generation) on the 1,000
videos of OpenSocial-Bench:

| Model / Method | ED ↓ | MAUVE ↑ | Style ↑ | Coverage ↑ | R-Prec Gap ↓ | CLIPScore Gap ↓ |
|---|---|---|---|---|---|---|
| Claude Sonnet 4.6 | 0.21 | 0.48 | 0.79 | 0.40 | 0.99 | 1.30 |
| GPT-5 | 0.17 | 0.54 | 0.82 | **0.42** | 0.87 | 1.15 |
| MatrAIx | 0.52 | 0.06 | 0.68 | 0.14 | 1.47 | 1.93 |
| Direct Generation (Gemma-4-12B) | 0.25 | 0.33 | 0.82 | 0.29 | 0.93 | 1.23 |
| **Kaleido (Gemma-4-12B)** | **0.16** | **0.75** | **0.85** | 0.35 | **0.77** | **1.14** |

We also apply Kaleido to three existing tasks: Video2Reaction (movie clips), WildSCOPE (Reddit) and MF-LLM (Weibo).

## Code

| path | what |
|---|---|
| `kaleido/` | the method: `s1/` (perspective map), `s2/` (population simulation), `domains/` (video, movie clip, Reddit, Weibo inputs) |
| `opensocial_bench/` | the benchmark metrics; usable on its own for any system's sections ([README](opensocial_bench/README.md)) |
| `scripts/main/` | the main experiment: data preparation, Stage II settings, `run.sh` end to end |
| `tasks/` | the three downstream tasks: `video2reaction/`, `wildscope/`, `mfllm_weibo/` |
| `scripts/serve.sh`, `configs/` | vLLM servers per phase; GPU layouts for 4 or 8 B200 |
| `third_party/` | the evaluation code of MF-LLM and PluralEval (WildSCOPE) that the downstream tasks score with |

Setup, models, data and commands: **[GETTING_STARTED.md](GETTING_STARTED.md)**.

## Acknowledgements

We thank the authors of the following projects, whose code and data this release builds on:
[vLLM](https://github.com/vllm-project/vllm) for model serving;
[MAUVE](https://github.com/krishnap25/mauve) for the distribution metric of OpenSocial-Bench;
[Video2Reaction](https://github.com/Information-Fusion-Lab-Umass/video2reaction),
[PluralEval](https://github.com/GaganVM/ACL26-PluralEval) (WildSCOPE) and
[MF-LLM](https://github.com/Miracle1207/Mean-Field-LLM) for the downstream tasks, their data and their evaluation code;
[Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift), [Urban Dictionary](https://www.urbandictionary.com) and the
[Wikimedia dumps](https://dumps.wikimedia.org) for the outside knowledge of the agent's search tool.

## Citation

```bibtex
@article{yang2026kaleido,
  title   = {Hearing the Crowd Before It Speaks: Open-Ended Social Response Generation from Videos},
  author  = {Yang, Ruiqi and Zhou, Qinhong and Mayank, Fnu and Jing, Xing and Chen, Jiaben and Yang, Zeyuan and Shi, Jianbo and Gan, Chuang},
  journal = {arXiv preprint arXiv:2612.33521},
  year    = {2026}
}
```
