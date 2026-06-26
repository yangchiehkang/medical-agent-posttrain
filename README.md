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
│  ├─ dev/            # Development data
│  ├─ kb/             # Local medical knowledge base artifacts
│  ├─ processed/      # Processed QA data
│  ├─ raw/            # Raw medical QA data
│  ├─ test/           # Test data
│  └─ train/          # Training data
│
├─ scripts/
│  ├─ download_dataset.py
│  ├─ process_data.py
│  ├─ label_data.py
│  ├─ build_prompt_data.py
│  ├─ build_agent_data.py
│  ├─ build_kb.py
│  └─ select_manual_refine_candidates.py
│
├─ tools/
│  ├─ agent_loop.py
│  ├─ calculator.py
│  ├─ kb_retriever.py
│  └─ __init__.py
│
├─ logs/
│  └─ experiment_log.md
│
├─ environment.yml
├─ requirements.txt
└─ README.md
```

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

The fine-tuning corpus contains approximately **1,200 agent-style training samples**.

| Split | Size |
|---|---:|
| Training | 1,100 |
| Development / inspection | 100 |

The final executable evaluation uses a small representative benchmark of five manually selected Chinese medical tasks covering:

- Retrieval
- Drug interaction analysis
- Dosage calculation
- Direct answer
- Error recovery

The raw dataset and large generated artifacts are not included in the public repository.

---

## Evaluation

The project evaluates agent behavior using the following metrics:

- Format compliance rate
- Tool-use accuracy
- Task completion rate
- Final-answer correctness
- Error recovery completion
- Average reasoning steps

### Comparison with Base Model

| Model | Format Compliance | Tool Accuracy | Completion | Correctness |
|---|---:|---:|---:|---:|
| Base Qwen2.5-3B-Instruct | 40.0% | 33.3% | 80.0% | 60.0% |
| Post-trained Model | 100.0% | 83.3% | 100.0% | 80.0% |

The post-trained model shows clear improvement in structured agent behavior, especially in format compliance, tool-use accuracy, and task completion.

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

- Agent post-training greatly improves structured output behavior.
- The model learns to follow the Thought / Action / Observation / Final Answer protocol.
- Tool-use accuracy improves compared with the base model.
- The model can use local retrieval to produce more grounded medical answers.
- The model can recover from weak retrieval by giving cautious fallback responses.
- The main remaining weaknesses are dosage calculation, multi-step reasoning, and fully valid tool-call argument generation.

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

## Author

**Yang Jiekang**

Shenzhen, China

Project completed in April 2026.
