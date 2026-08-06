# Medical Agent Post-Training

Agent Post-Training of a Chinese Medical LLM with Local Retrieval and Calculator Tools

## Overview

This project explores agent-oriented post-training for a Chinese medical large language model. Instead of fine-tuning the model only on standard question-answer pairs, the project trains the model to generate structured agent trajectories containing:

- Thought
- Action
- Observation
- Final Answer

The goal is to improve the model’s ability to follow an agent reasoning protocol, use local tools, and answer Chinese medical questions more reliably.

The project uses **Qwen2.5-3B-Instruct** as the backbone model and applies **4-bit LoRA fine-tuning** for parameter-efficient training. Two local tools are integrated into the agent system:

- A medical knowledge retrieval tool based on a local FAISS vector store
- A calculator tool for numerical reasoning

A custom ReAct-style inference loop is implemented to parse model actions, execute tools, return observations, and continue until the model produces a final answer.

---

## Key Features

- Chinese medical question-answering agent
- Agent-style post-training with ReAct trajectories
- Qwen2.5-3B-Instruct backbone
- 4-bit quantization with LoRA fine-tuning
- Local medical knowledge retrieval tool
- Local calculator tool
- FAISS-based vector retrieval
- Custom ReAct-style agent inference loop
- Comparison between base model and post-trained model
- Agent evaluation with format, tool-use, completion, and correctness metrics

---

## Project Structure

```text
medical-agent-posttrain/
├─ data/
│  ├─ agent/          # Agent-style training data
│  └─ kb/             # Local knowledge base index metadata (IDs only)
│
├─ scripts/
│  ├─ download_dataset.py
│  ├─ process_data.py
│  ├─ label_data.py
│  ├─ build_prompt_data.py
│  ├─ build_agent_data.py
│  ├─ build_kb.py
│  ├─ rebuild_kb_text.py
│  └─ select_manual_refine_candidates.py
│
├─ tools/
│  ├─ agent_loop.py
│  ├─ calculator.py
│  ├─ kb_retriever.py
│  └─ __init__.py
│
├─ NLP_Assignment3_225010280.ipynb   # Colab training + evaluation notebook
├─ environment.yml
├─ requirements.txt
├─ LICENSE
└─ README.md
```

`data/raw/`, `data/processed/`, `data/train/`, `data/dev/`, `data/test/`, `logs/`
and `outputs/` are produced locally by the scripts above and are excluded from
the repository by `.gitignore`.

---

## Method

The project follows a complete agent post-training pipeline.

### 1. Data Processing

Raw Chinese medical consultation samples are cleaned and converted into structured training examples.

Each raw sample contains:

- User medical question
- Reference answer

The data is then transformed into agent-style trajectories.

### 2. Agent Trajectory Construction

Each training sample is formatted as:

```text
[System]
You are a Chinese medical expert agent.
Available tools: retrieve_from_kb(query), calculator(expression)

[User]
Medical question

[Assistant]
Thought: ...
Action: ...
Observation: ...
Final Answer: ...
```

This teaches the model not only to answer, but also to decide when to use tools and how to structure intermediate reasoning steps.

### 3. Local Tool Integration

The project implements two locally executable tools.

#### Medical KB Retriever

The retrieval tool searches a local medical knowledge base using sentence embeddings and FAISS.

It is used for questions involving:

- Drug adverse reactions
- Medical definitions
- Drug interactions
- General health knowledge

#### Calculator

The calculator tool evaluates mathematical expressions locally.

It is used for questions involving:

- Dosage calculation
- Unit conversion
- Simple numerical reasoning

### 4. Agent Inference Loop

The custom agent loop follows a ReAct-style process:

1. The model generates a Thought and possible Action
2. The system parses the Action
3. The selected tool is executed
4. The Observation is appended to the conversation
5. The model continues until it outputs Final Answer

This allows evaluation of actual tool-using behavior instead of only static text generation.

---

## Training Setup

| Item | Setting |
|---|---|
| Backbone model | Qwen2.5-3B-Instruct |
| Fine-tuning method | LoRA |
| Quantization | 4-bit NF4 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Training epochs | 3 |
| Batch size | 2 |
| Gradient accumulation | 2 |
| Learning rate | 2e-5 |
| Scheduler | Cosine |
| Retrieval backend | FAISS |
| Tool runtime | Local Python functions |

LoRA is applied to:

```text
q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj
```

---

## Dataset

The fine-tuning corpus contains **200 agent-style trajectories**
(`data/agent/agent_train_seed.jsonl`). All 200 are used for training; there is
no held-out development or test split. A separate file of **50** manual-refinement
candidates (`data/agent/manual_refine_candidates.jsonl`) is used for qualitative
inspection only and is not a validation set.

The final executable evaluation uses a small representative benchmark of five manually selected Chinese medical tasks covering:

- Retrieval
- Drug interaction analysis
- Dosage calculation
- Direct answer
- Error recovery

The raw dataset and large generated artifacts are not included in the public repository.

---

## Evaluation

### Scoring rubric

The metric names below are convenient labels for a set of deliberately shallow,
string-level checks. The table states what the evaluation code in
`NLP_Assignment3_225010280.ipynb` actually tests, so the numbers are not read as
stronger claims than they support.

| Metric | What the code actually checks |
|---|---|
| Format compliance rate | A trajectory is non-compliant only if a generation round contains **neither** an `Action:` line **nor** a `Final Answer:` line. A single `Action:` line is sufficient to pass. The Thought / Action / Observation / Final Answer structure is **not** validated. |
| Task completion rate | The regex `Final Answer:\s*(.*)` matches anything. |
| Tool-use accuracy | A tool call counts as invalid **only** if the returned observation string starts with `Error`. Retrieval relevance and arithmetic correctness are **not** checked. The denominator is the **total number of tool calls across all queries** (6), not the number of queries (5). |
| Final-answer correctness | `all(keyword in final_answer for keyword in gold_keywords)` — plain substring containment, no semantic judgement. |
| Average steps | Counts **generation rounds**, not tool calls. One round that emits two `Action:` lines still counts as one step, which is why average steps is 1.0 while six tool calls were executed. |
| Error recovery completion | Task completion restricted to the single `error_recovery` query. |

Evaluation conditions: **n = 5 queries, greedy decoding (`do_sample=False`), no
random seed set, a single run, no repetitions and therefore no variance
estimate.** The aggregation helpers `summarize_results` and `print_summary` are
called by the notebook but their defining cell is not present in it; the table
above was reconstructed from the per-query metrics that `run_agent` records.

### Comparison with Base Model

| Model | Format Compliance | Tool Accuracy | Completion | Correctness |
|---|---:|---:|---:|---:|
| Base Qwen2.5-3B-Instruct † | 40.0% | 33.3% | 80.0% | 60.0% |
| Post-trained Model | 100.0% | 83.3% | 100.0% | 80.0% |

† Base-model numbers were produced by an evaluation run whose code is not
included in this repository and cannot be reproduced from the published code.

The post-trained model's absolute scores on format compliance, tool-use accuracy
and task completion are reported above and in the next section; because the
base-model row is not reproducible from this repository, no causal claim about
the effect of post-training is made here.

---

## Post-trained Model Results

| Metric | Result |
|---|---:|
| Number of queries | 5 |
| Format compliance rate | 100.0% |
| Task completion rate | 100.0% |
| Tool-use accuracy | 83.3% |
| Final-answer correctness | 80.0% |
| Average steps | 1.0 |
| Error recovery completion | 100.0% |

---

## Example Tasks

The evaluation set includes tasks such as:

| Type | Example |
|---|---|
| Retrieval | What are the common adverse reactions of amoxicillin? |
| Retrieval | What are the risks of using aspirin and warfarin together? |
| Calculation | A child weighs 30kg. The recommended amoxicillin dose is 25–50mg/kg/day, divided into 3 doses. What is the dosage range per dose? |
| Direct Answer | What is fever? |
| Error Recovery | Can ibuprofen and amoxicillin be taken together? |

---

## Key Findings

- On all five evaluation queries the post-trained model emitted a parseable
  `Action:` or `Final Answer:` line and reached a final answer.
- The model produces output in the Thought / Action / Observation / Final Answer
  shape it was trained on.
- One of six tool calls was malformed: the model emitted a bare
  `retrieve_medical_knowledge` with no arguments, which raised a `TypeError`.
- The model produced cautious fallback answers when retrieval returned nothing
  useful, referring the user to a physician or pharmacist.
- Dosage calculation remains the clearest failure: on the one calculation query
  the model computed `(25+50)/3` instead of the required `25*30/3` to `50*30/3`
  range, and answered 41.67–83.33 mg where the correct range is 250–500 mg.
- These observations come from a single greedy run over five queries. They
  describe the behaviour of one checkpoint on one small benchmark and should not
  be read as a measurement of what post-training causes.

---

## Limitations

**Displayed observations are not always the tool's real output.** The agent loop
in `run_agent` logs the model's own generated text whenever that text already
contains an `Observation:` line, and discards the string that
`execute_tool` actually returned:

```python
if len(actions) > 0 and not has_observation(response):
    response_for_log = response + "\n" + "\n".join(obs_lines)
else:
    response_for_log = response          # real tool output dropped
```

The consequence is visible in the saved trajectories. The notebook's retrieval
tool is backed by eight hardcoded documents and always returns strings of the
form `[1] (score=0.812) ...`, yet the recorded observations include
`摘要：...`, `暂无相关医学资料`, `暂无相关信息` and `暂无相关文献找到` — none of
which the retriever can emit. Those lines were generated by the model, not
returned by a tool, and some final answers therefore contain drug information
that is not present in the knowledge base at all.

The scored metrics are unaffected: `tool_calls_valid` and `tool_calls_invalid`
are incremented from the real `execute_tool` return value, not from the log. It
is the displayed trajectories that are unreliable, not the tool-use numbers.

**Observations are a subset of the final answer.** In the training trajectories
the `Observation:` content is largely reproduced in the `Final Answer:` text, so
the format rewards copying retrieved text forward rather than reasoning over it.

**Scale.** Five evaluation queries, one greedy run, no seed, no repetitions. No
confidence interval can be attached to any number in this repository.

---

## How to Run

### 1. Install dependencies

Using pip:

```bash
pip install -r requirements.txt
```

Or using conda:

```bash
conda env create -f environment.yml
conda activate medical-agent-posttrain
```

---

### 2. Prepare data

```bash
python scripts/download_dataset.py
python scripts/process_data.py
python scripts/build_prompt_data.py
python scripts/build_agent_data.py
```

---

### 3. Build local knowledge base

```bash
python scripts/build_kb.py
```

---

### 4. Run the agent loop

```bash
python tools/agent_loop.py
```

---

## Important Notes

This project is for research and educational purposes only.

It is not intended to provide professional medical diagnosis or treatment advice. Medical answers generated by the model should not be used as a substitute for advice from qualified healthcare professionals.

The public repository does not include:

- Full raw medical dataset
- Large vector index files
- Model checkpoints
- Private or local experiment artifacts

These files should be regenerated locally if needed.

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- LoRA
- BitsAndBytes
- Qwen2.5-3B-Instruct
- FAISS
- Sentence embeddings
- ReAct-style agent loop
- Local tool execution

---

## License and Attribution

### This repository

The code in this repository is licensed under the **Apache License 2.0**.
See [`LICENSE`](LICENSE). Copyright 2026 Jiekang Yang.

### Dataset

Training and knowledge-base text derive from
**[FreedomIntelligence/Huatuo26M-Lite](https://huggingface.co/datasets/FreedomIntelligence/Huatuo26M-Lite)**,
released under the Apache License 2.0.

> Li et al., *Huatuo-26M, a Large-scale Chinese Medical QA Dataset*,
> [arXiv:2305.01526](https://arxiv.org/abs/2305.01526)

Note on the upstream answers: in Huatuo26M-Lite the answer field is not the
original physician reply. The upstream authors used ChatGPT to rewrite the
original answers, so the text is model-rewritten medical content rather than
verbatim clinical advice.

What this repository does and does not carry:

- `data/kb/kb_meta.json` contains **identifiers only** (`source_index`,
  `chunk_id`). The upstream question and answer text was removed from it. Run
  `scripts/rebuild_kb_text.py` to restore that text locally after regenerating
  the dataset splits.
- `data/agent/agent_train_seed.jsonl` and
  `data/agent/manual_refine_candidates.jsonl` **do contain upstream
  Huatuo26M-Lite question and answer text**, embedded in the ReAct trajectories
  built for this project. It is redistributed here under the upstream
  Apache-2.0 licence and the attribution above.

### Backbone model

**Qwen2.5-3B-Instruct** is released under the **Qwen Research License**, which
restricts commercial use. Note that this differs from the rest of the Qwen2.5
family: all Qwen2.5 open-weight models are Apache-2.0 **except the 3B and 72B
variants**. Anyone reusing this project commercially must substitute a backbone
whose licence permits it.

---

## Author

**Jiekang Yang**

Shenzhen, China

Project completed in April 2026.
