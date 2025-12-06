# TextVQA Visual Understanding Project

This project implements visual question answering using the TextVQA dataset with Qwen2.5-VL-3B model.

## Project Structure

```
vlm/
├── run.py                      # Main entry point
├── config.yaml                 # Configuration file
├── src/
│   ├── data_loader.py          # Dataset loading and preprocessing
│   ├── model.py                # Model initialization and LoRA setup
│   ├── metrics.py              # Evaluation metrics (Accuracy, BLEU, etc.)
│   ├── evaluate_zeroshot.py    # Zero-shot evaluation script
│   ├── train_lora.py           # LoRA fine-tuning script
│   ├── evaluate_finetuned.py   # Fine-tuned model evaluation
│   └── analyze_results.py      # Results visualization and analysis
├── textvqa_data/
│   └── data/                   # TextVQA dataset (parquet files)
├── outputs/                    # Evaluation outputs and predictions
└── checkpoints/                # Model checkpoints
```

## Quick Start

### 1. Zero-shot Evaluation (Quick Test)

```bash
# Test with 100 samples
python run.py zeroshot --max_samples 100

# Full validation set
python run.py zeroshot --split validation
```

### 2. LoRA Fine-tuning

```bash
# Quick test with 1000 training samples
python run.py train --max_train_samples 1000 --num_epochs 1

# Full training (3 epochs)
python run.py train --num_epochs 3
```

### 3. Evaluate Fine-tuned Model

```bash
python run.py evaluate --lora_path checkpoints/run_XXXXXXXX_XXXXXX/best_model
```

### 4. Analyze Results

```bash
# Single model analysis
python run.py analyze --predictions outputs/predictions_zeroshot_xxx.json --model_name zeroshot

# Compare zero-shot vs fine-tuned
python run.py analyze \
    --predictions outputs/predictions_zeroshot_xxx.json \
    --predictions_compare outputs/predictions_finetuned_xxx.json
```

## Evaluation Metrics

- **Accuracy (Primary)**: TextVQA accuracy with exact string matching
- **Exact Match**: Percentage of predictions matching any annotator
- **BLEU**: N-gram overlap score
- **METEOR**: Harmonic mean of precision and recall
- **ROUGE-L**: Longest common subsequence based metric
- **F1 Score**: Token-level F1

## Model Details

- **Base Model**: Qwen2.5-VL-3B-Instruct
- **Fine-tuning**: LoRA with 4-bit quantization
- **LoRA Rank**: 16
- **LoRA Alpha**: 32

## Requirements

- Python 3.8+
- PyTorch 2.0+
- transformers
- peft
- bitsandbytes
- accelerate
- pandas
- pillow
- tqdm
