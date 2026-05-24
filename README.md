# 🐍 MAMBA — Memory-Augmented Model for Behavior Analysis

> **M**emory **A**ugmentation · **M**odel for **B**ehavior **A**nalysis

MAMBA is a fully functional AI project for long-text generation, sequence analysis, and behavior modeling using state-space inspired architecture built on top of HuggingFace Transformers.

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🧠 Memory Augmentation | Sliding-window + summary memory for long-context processing |
| 📊 Behavior Analysis | Attention & entropy-based behavior visualization |
| ✍️ Long Text Generation | Chunked generation with memory coherence |
| 🌊 Diffusion Language Modeling | Score-based denoising text generation |
| 🔀 Flow-based Sequences | Normalizing-flow-inspired sequence transformation |
| 🖥️ Gradio Interface | Interactive web demo for real-time inference |
| 📈 Evaluation Metrics | Perplexity, BLEU, entropy, memory-usage tracking |
| 📋 Logging System | Rich console + file logging via Loguru |

---

## 🗂️ Project Structure

```
MAMBA_Project/
│
├── data/                  # Datasets (sample + custom)
├── models/                # Saved checkpoints
├── notebooks/             # Jupyter notebooks
├── outputs/               # Generated text & graphs
├── src/
│   ├── model.py           # MAMBA model architecture
│   ├── preprocess.py      # Data preprocessing pipeline
│   ├── train.py           # Training loop with logging
│   ├── inference.py       # Inference & text generation
│   └── utils.py           # Metrics, visualization, helpers
├── app/
│   └── app.py             # Gradio web interface
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## ⚙️ Installation

```bash
# 1. Clone the repo
git clone https://github.com/yourname/MAMBA_Project.git
cd MAMBA_Project

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Training

```bash
python src/train.py \
  --data_path data/sample_dataset.txt \
  --output_dir models/ \
  --epochs 5 \
  --batch_size 4 \
  --max_length 512 \
  --lr 3e-4
```

### Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_path` | `data/sample_dataset.txt` | Path to training text file |
| `--output_dir` | `models/` | Directory to save checkpoints |
| `--epochs` | `5` | Number of training epochs |
| `--batch_size` | `4` | Batch size |
| `--max_length` | `512` | Max token length |
| `--lr` | `3e-4` | Learning rate |
| `--model_name` | `gpt2` | Base HuggingFace model |

---

## 🤖 Inference

```bash
python src/inference.py \
  --prompt "The future of artificial intelligence" \
  --max_new_tokens 200 \
  --temperature 0.8 \
  --mode standard
```

### Inference Modes

| Mode | Description |
|---|---|
| `standard` | Standard autoregressive generation |
| `memory` | Memory-augmented generation (long context) |
| `diffusion` | Score-based diffusion decoding |
| `flow` | Flow-based sequence generation |

---

## 🌐 Gradio Web Interface

```bash
python app/app.py
```

Then open `http://localhost:7860` in your browser.

---

## 📊 Evaluation

```bash
python src/utils.py --evaluate --model_path models/mamba_model --data_path data/sample_dataset.txt
```

---

## 📈 Example Output

```
Prompt: "In a world where memory is the currency of power,"

Generated:
In a world where memory is the currency of power, those who control
the archives control the future. The great libraries of Alexandria
were not burned by accident — they were the first casualty of a
war fought not with swords, but with silence. Centuries later,
the pattern repeats itself in silicon and fiber-optic cable...
```

---

## 🔌 API Documentation

### `MAMBAModel`

```python
from src.model import MAMBAModel

model = MAMBAModel(model_name="gpt2", device="cuda")
output = model.generate(
    prompt="Once upon a time",
    max_new_tokens=150,
    temperature=0.9,
    mode="memory"
)
print(output.text)
```

### `MemoryBank`

```python
from src.model import MemoryBank

memory = MemoryBank(max_size=10)
memory.add(context_embedding)
relevant = memory.retrieve(query_embedding, top_k=3)
```

---

## 📸 Screenshots

> Place screenshots in `outputs/screenshots/`:
> - `outputs/screenshots/gradio_interface.png`
> - `outputs/screenshots/training_curves.png`
> - `outputs/screenshots/behavior_analysis.png`

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

*Built with ❤️ using PyTorch + HuggingFace + Gradio*
"# mamba" 
