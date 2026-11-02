# SANS-SQL: Schema-Aware Neuro-Symbolic Text-to-SQL with Query Validation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![HuggingFace PEFT](https://img.shields.io/badge/%F0%9F%A4%97%20PEFT-LoRA%2FQLoRA-yellow)](https://github.com/huggingface/peft)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder--7B--Instruct-blueviolet)](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
[![Benchmark](https://img.shields.io/badge/Benchmark-Spider%201.0-green.svg)](https://yale-lily.github.io/spider)

> **M.Tech Project Report & Implementation**  
> **Authors:** Adithya Ramesh Shenoy & Uzair Afnan Farooq Shaikh  
> **Mentors:** Prof. Mansi Kulkarni & Prof. Anushree Rewale  
> **Department:** Computer Engineering and Information Technology, Veermata Jijabai Technological Institute (VJTI), Mumbai

---

## 📌 Overview

**SANS-SQL (Schema-Aware Neuro-Symbolic SQL)** is an end-to-end neuro-symbolic framework designed to translate natural language questions into accurate, executable SQL queries over complex relational databases. 

While Large Language Models (LLMs) excel at semantic understanding, purely neural generators frequently suffer from hallucinations—including invalid column references, nonexistent table names, illegal foreign-key joins, and syntax errors. SANS-SQL resolves these issues by marrying the generative capability of fine-tuned code LLMs with a deterministic, rule-based symbolic verification and repair engine.

```
+--------------------------+       +-------------------------------+       +--------------------------+
|          Tier 1          |       |            Tier 2             |       |          Tier 3          |
|  Neural SQL Generator    | ----> |   Symbolic Schema Validator   | ----> |  Symbolic Repair Engine  |
| (Qwen2.5-Coder-7B QLoRA) |  SQL  | (AST & Schema Introspection)  |  Fix  | (Levenshtein Alignment)  |
+--------------------------+       +-------------------------------+       +--------------------------+
                                                                                         |
                                                                                         v
                                                                                Executable SQL Query
```

---

## 🚀 Key Results & Highlights

Neuro-symbolic validation and repair consistently boosted execution accuracy across all evaluated model backbones on the **Spider 1.0** benchmark:

| Model Backbone | Parameters | Raw Execution Accuracy | Neuro-Symbolic Accuracy | Absolute Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-Coder-7B-Instruct** | **7.6B** | **74.2%** | **82.5%** | **+8.3%** |
| **DeepSeek-Coder-6.7B** | 6.7B | 71.5% | 80.2% | **+8.7%** |
| **Qwen2.5-Coder-1.5B** | 1.5B | 58.1% | 66.4% | **+8.3%** |
| **Google Flan-T5-Base** | 250M | 44.8% | 51.3% | **+6.5%** |

### Accuracy Comparison
![Execution Accuracy Plot](accuracy_plot.png)

### Fine-Tuning Loss Curve (Qwen2.5-Coder-7B)
![Training Loss Plot](loss_plot.png)

---

## 🏗️ System Architecture

### 1. Tier 1: Neural SQL Generator
- **Backbone**: `Qwen/Qwen2.5-Coder-7B-Instruct` fine-tuned with 4-bit NormalFloat (NF4) quantization via `bitsandbytes` and PEFT LoRA (rank $r=16$, $\alpha=32$).
- **Schema Augmentation**: The target SQLite database schema is introspected at runtime, serialised into DDL statements (including tables and column types), and prefixed to the natural language prompt.
- **Target**: Executable SQL query corresponding to the Spider benchmark's gold standard.

### 2. Tier 2: Symbolic Schema Validator
- Deterministic validator that extracts table and column references from candidate SQL queries via abstract syntax tree (AST) traversal and token analysis.
- Compares extracted tokens against the verified database schema (`sqlite_master` and `PRAGMA table_info`).
- Flags syntax errors, mismatched tables, hallucinated attributes, and incompatible join keys before query execution.

### 3. Tier 3: Symbolic Repair Engine
- Intercepts invalid tokens and computes Levenshtein distance against known valid schema entities in the active database.
- Corrects "near-miss" hallucinations (e.g., repairing `emp_name` to `employee_name` or matching table alias discrepancies).
- Emits clean, schema-consistent SQL ready for runtime execution against the SQLite database engine.

---

## 📂 Repository Structure

```
SANS-SQL/
├── Qwen_Final.ipynb              # Complete end-to-end pipeline (training, evaluation, Gradio app)
├── NLP Project Report.pdf        # Complete academic project report
├── NLP Project PPT.pdf           # Project presentation slide deck
├── accuracy_plot.png             # Execution accuracy benchmark visualization
├── loss_plot.png                 # Qwen2.5-Coder-7B training loss plot
├── training_loss.csv             # Step-by-step training loss logs
├── qwen_sql_checkpoint/          # Fine-tuned LoRA adapter & tokenizer files
│   ├── adapter_config.json       # LoRA configuration
│   ├── adapter_model.safetensors # Fine-tuned adapter weights (~20MB)
│   ├── chat_template.jinja       # Jinja chat formatting template
│   ├── tokenizer.json            # Tokenizer vocabulary and merges
│   ├── tokenizer_config.json     # Tokenizer configuration
│   └── README.md
├── checkpoint-438/               # Intermediate training checkpoint at step 438
├── checkpoint-876/               # Intermediate training checkpoint at step 876
├── Models/                       # Saved artifacts directory
├── .gitignore                    # Ignored artifacts & virtual environments
└── README.md                     # Project documentation
```

---

## 💻 Getting Started

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (e.g., NVIDIA T4 / V100 / A100) with >= 16GB VRAM (for 4-bit QLoRA inference or fine-tuning)

### Installation

Clone the repository and install required packages:

```bash
git clone https://github.com/ashenoydev/SANS-SQL.git
cd SANS-SQL
pip install -q -U torch transformers peft bitsandbytes accelerate datasets matplotlib gradio
```

### Loading the Fine-Tuned Model in Python

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
ADAPTER_PATH = "./qwen_sql_checkpoint"

# 4-bit Quantization Configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load Tokenizer & Base Model
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

# Load Fine-tuned SANS-SQL LoRA Adapter
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()
print("SANS-SQL model successfully loaded!")
```

### Running Inference with Symbolic Repair

```python
from Qwen_Final import neuro_symbolic_repair  # or run the definitions directly from Qwen_Final.ipynb

nl_query = "List all employees whose salary is greater than 50000"
db_id = "company_database"

# 1. Generate Raw SQL with Model
# raw_sql = generate_sql(model, tokenizer, nl_query, db_id)

# 2. Deterministic Repair via SANS-SQL Engine
# repaired_sql = neuro_symbolic_repair(raw_sql, db_id)
# print("Repaired SQL:", repaired_sql)
```

### Interactive Gradio Dashboard

The notebook includes a built-in Gradio web app for live interactive testing:
1. Open `Qwen_Final.ipynb` in Google Colab or local Jupyter.
2. Run the cells sequentially up to Cell 8 (Live Inference Gradio Dashboard).
3. Query the model in real time and inspect raw vs. neuro-symbolic repaired SQL.

---

## 📄 Documentation

For full details on methodology, dataset pre-processing, theoretical underpinnings, error categorization, and ablation studies, refer to:
- 📖 [NLP Project Report (PDF)](NLP%20Project%20Report.pdf)
- 📊 [NLP Project Presentation (PDF)](NLP%20Project%20PPT.pdf)

---

## 📜 Citation & Acknowledgements

This research was conducted as part of the M.Tech curriculum in Computer Engineering (Artificial Intelligence and Data Science) at **Veermata Jijabai Technological Institute (VJTI)**, Mumbai.

We thank the creators of the [Spider 1.0 Benchmark](https://yale-lily.github.io/spider) and the open-source community behind the Qwen, Hugging Face, and PEFT libraries.
