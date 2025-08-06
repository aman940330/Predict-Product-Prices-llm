
# LLM-Based Product Price Estimator using Meta-Llama 3.1-8B + QLoRA + PEFT

This project builds and evaluates a fine-tuned large language model (LLM) that estimates product prices from descriptive prompts using Meta's LLaMA 3.1-8B model. The model is fine-tuned using the QLoRA method and PEFT (Parameter-Efficient Fine-Tuning) for optimized memory usage.

---

## Overview

The key components of this project include:

- Fine-tuning Meta-LLaMA-3.1-8B using QLoRA & PEFT on a product price dataset.
- Quantized model loading in 8-bit and 4-bit to reduce memory footprint.
- Inference and evaluation using top-k decoding.
- Visualization and reporting of model performance.

---

## Setup Instructions

### Install Dependencies

Run the following to install all required packages:

```bash
pip install -q --upgrade torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -q requests==2.32.3 bitsandbytes==0.46.0 transformers==4.48.3 accelerate==1.3.0 datasets==3.2.0 peft==0.14.0 trl==0.14.0 matplotlib wandb
````

---

## Authentication

### HuggingFace Token

You must store your HuggingFace access token in Colab secrets:

```python
from google.colab import userdata
from huggingface_hub import login

hf_token = userdata.get("HF_TOKEN")
login(hf_token, add_to_git_credential=True)
```

### Weights & Biases (Optional for logging)

```python
import wandb

wandb_api_key = userdata.get('WANDB_API_KEY')
os.environ["WANDB_API_KEY"] = wandb_api_key
wandb.login()
```

---

## Dataset

The dataset must be hosted on the Hugging Face Hub:

```
Dataset name: ed-donner/pricer-data
```

Each entry should be a dictionary with the keys:

* `"text"`: The product description prompt.
* `"price"`: The actual price (float).

---

## Fine-Tuning the Model

The fine-tuning uses **QLoRA + PEFT** for efficient training.

### LoRA Configuration:

```python
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1
TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]
```

### Training Configuration:

```python
EPOCHS = 1
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
OPTIMIZER = "paged_adamw_32bit"
LR_SCHEDULER_TYPE = "cosine"
```
---

## Inference

### Price Extraction Logic

```python
def extract_price(response):
    # Parses the predicted string to extract numerical price
```

### Single Prediction

```python
def model_predict(prompt: str) -> float:
    # Uses greedy decoding with max_new_tokens=3
```

### Improved Prediction (Top-K Weighted Average)

```python
def improved_model_predict(prompt: str, device="cuda") -> float:
    # Uses softmax-weighted top-K token decoding (K=3)
```

---

## Evaluation

Run model evaluation and generate performance reports:

```python
Tester.test(improved_model_predict, test_dataset)
```

Metrics:

* Absolute error
* RMSLE (Root Mean Squared Logarithmic Error)
* Visual plot of predicted vs. actual prices
---

## Model Artifacts

* **Base Model**: `meta-llama/Meta-Llama-3.1-8B`
* **Fine-tuned Model**: `ed-donner/pricer-YYYY-MM-DD_HH.MM.SS`
* **Tokenizer**: Comes from the base model
* **Quantization**: Uses 4-bit (`nf4`) or 8-bit precision with `BitsAndBytesConfig`

---

## Visualization

Matplotlib is used to render a scatterplot comparing model estimates to actual ground truth values.

---

## Notes

* The fine-tuning and inference pipeline is designed for Colab or A100 GPU environments.
* Logging to [Weights & Biases](https://wandb.ai/) is optional but recommended for tracking metrics.
* Tokenization behavior varies slightly between LLaMA, QWEN, PHI, GEMMA models — you can experiment with different base models.

---

## Acknowledgments

* Inspired by work from HuggingFace, Meta, and contributors from the PEFT/QLoRA community.

---

## Links

* [HuggingFace Transformers](https://github.com/huggingface/transformers)
* [PEFT (Parameter Efficient Fine-Tuning)](https://github.com/huggingface/peft)
* [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes)
* [Transformers Reinforcement Learning (TRL)](https://github.com/huggingface/trl)

