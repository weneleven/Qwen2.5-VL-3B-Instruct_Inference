"""
LoRA Fine-tuning Script for TextVQA
Fine-tunes Qwen2.5-VL with LoRA adapters on TextVQA training set
"""

import os
import sys
import json
import argparse
from datetime import datetime
from collections import Counter
import io

import torch
from torch.utils.data import DataLoader
from transformers import (
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)
from tqdm import tqdm
from PIL import Image

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import TextVQADataset
from src.model import get_model_and_processor, save_lora_weights, get_generation_config
from src.metrics import compute_all_metrics, print_metrics


class TrainingConfig:
    """Training configuration"""
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        data_dir: str = "textvqa_data/data",
        output_dir: str = "checkpoints",
        # LoRA config
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        # Training config
        num_epochs: int = 3,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 8,
        learning_rate: float = 2e-4,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        # Data config
        max_train_samples: int = None,
        max_val_samples: int = 500,
        # Other
        use_4bit: bool = True,
        seed: int = 42,
        eval_steps: int = 500,
        save_steps: int = 500,
        logging_steps: int = 50,
    ):
        self.model_name = model_name
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.max_train_samples = max_train_samples
        self.max_val_samples = max_val_samples
        self.use_4bit = use_4bit
        self.seed = seed
        self.eval_steps = eval_steps
        self.save_steps = save_steps
        self.logging_steps = logging_steps


def get_most_common_answer(answers):
    """Get the most common answer from the answer list"""
    if answers is None or len(answers) == 0:
        return ""
    counter = Counter(answers)
    return counter.most_common(1)[0][0]


def prepare_training_batch(batch, processor, device):
    """Prepare a batch for training"""
    images = []
    questions = []
    answers = []

    for sample in batch:
        images.append(sample["image"])
        questions.append(sample["question"])
        answers.append(get_most_common_answer(sample["answers"]))

    # Create conversation format with answer for training
    conversations = []
    for q, a in zip(questions, answers):
        conv = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{q}\nAnswer with only the exact text/number from the image, no explanation."}
                ]
            },
            {
                "role": "assistant",
                "content": a
            }
        ]
        conversations.append(conv)

    # Process with processor
    texts = [
        processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        for conv in conversations
    ]

    inputs = processor(
        text=texts,
        images=images,
        padding=True,
        return_tensors="pt",
    )

    # Move to device
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}

    # Create labels (same as input_ids for causal LM)
    inputs["labels"] = inputs["input_ids"].clone()

    return inputs


def collate_fn(batch):
    """Simple collate function that returns list of samples"""
    return batch


def evaluate_model(model, processor, dataset, max_samples=None, device="cuda"):
    """Evaluate model on validation set"""
    model.eval()
    predictions = []
    ground_truths = []

    num_samples = min(len(dataset), max_samples) if max_samples else len(dataset)
    gen_config = get_generation_config()

    with torch.no_grad():
        for idx in tqdm(range(num_samples), desc="Evaluating", leave=False):
            sample = dataset[idx]
            image = sample["image"]
            question = sample["question"]

            # Create conversation format
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"{question}\nAnswer with only the exact text/number from the image, no explanation."}
                    ]
                }
            ]

            text = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}

            output_ids = model.generate(**inputs, **gen_config)
            input_len = inputs["input_ids"].shape[1]
            generated_ids = output_ids[:, input_len:]
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            predictions.append(prediction)
            ground_truths.append(sample["answers"])

    metrics = compute_all_metrics(predictions, ground_truths)
    model.train()
    return metrics


def train(config: TrainingConfig):
    """Main training function"""
    print("="*60)
    print("TextVQA LoRA Fine-tuning")
    print("="*60)

    # Set seed
    torch.manual_seed(config.seed)

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(config.output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # Save config
    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(config), f, indent=2)

    # Load model with LoRA
    print("\nLoading model with LoRA...")
    model, processor = get_model_and_processor(
        model_name=config.model_name,
        use_4bit=config.use_4bit,
        use_lora=True,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
    )

    device = next(model.parameters()).device
    print(f"Model device: {device}")

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = TextVQADataset(
        data_dir=config.data_dir,
        split="train",
        max_samples=config.max_train_samples,
    )
    val_dataset = TextVQADataset(
        data_dir=config.data_dir,
        split="validation",
        max_samples=config.max_val_samples,
    )

    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Calculate training steps
    num_update_steps = len(train_loader) // config.gradient_accumulation_steps * config.num_epochs
    num_warmup_steps = int(num_update_steps * config.warmup_ratio)

    print(f"\nTraining configuration:")
    print(f"  Total samples: {len(train_dataset)}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  Total update steps: {num_update_steps}")
    print(f"  Warmup steps: {num_warmup_steps}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Scheduler
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_update_steps,
    )

    # Training loop
    model.train()
    global_step = 0
    best_accuracy = 0.0
    training_log = []

    print("\nStarting training...")

    for epoch in range(config.num_epochs):
        epoch_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.num_epochs}")

        for batch_idx, batch in enumerate(progress_bar):
            # Prepare batch
            inputs = prepare_training_batch(batch, processor, device)

            # Forward pass
            outputs = model(**inputs)
            loss = outputs.loss / config.gradient_accumulation_steps

            # Backward pass
            loss.backward()

            epoch_loss += loss.item() * config.gradient_accumulation_steps
            num_batches += 1

            # Update weights
            if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Logging
                if global_step % config.logging_steps == 0:
                    avg_loss = epoch_loss / num_batches
                    current_lr = scheduler.get_last_lr()[0]
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "lr": f"{current_lr:.2e}",
                    })
                    training_log.append({
                        "step": global_step,
                        "epoch": epoch + 1,
                        "loss": avg_loss,
                        "lr": current_lr,
                    })

                # Evaluation
                if global_step % config.eval_steps == 0:
                    print(f"\n[Step {global_step}] Running evaluation...")
                    metrics = evaluate_model(
                        model, processor, val_dataset,
                        max_samples=config.max_val_samples,
                        device=device
                    )
                    print_metrics(metrics, f"Validation (Step {global_step})")

                    training_log[-1]["val_accuracy"] = metrics["accuracy"]
                    training_log[-1]["val_exact_match"] = metrics["exact_match"]

                    # Save best model
                    if metrics["accuracy"] > best_accuracy:
                        best_accuracy = metrics["accuracy"]
                        best_path = os.path.join(run_dir, "best_model")
                        save_lora_weights(model, best_path)
                        print(f"New best model saved! Accuracy: {best_accuracy*100:.2f}%")

                # Save checkpoint
                if global_step % config.save_steps == 0:
                    checkpoint_path = os.path.join(run_dir, f"checkpoint-{global_step}")
                    save_lora_weights(model, checkpoint_path)

        # End of epoch
        avg_epoch_loss = epoch_loss / num_batches
        print(f"\nEpoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")

        # Epoch evaluation
        print("Running epoch-end evaluation...")
        metrics = evaluate_model(
            model, processor, val_dataset,
            max_samples=config.max_val_samples,
            device=device
        )
        print_metrics(metrics, f"Validation (Epoch {epoch+1})")

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_path = os.path.join(run_dir, "best_model")
            save_lora_weights(model, best_path)
            print(f"New best model saved! Accuracy: {best_accuracy*100:.2f}%")

    # Save final model
    final_path = os.path.join(run_dir, "final_model")
    save_lora_weights(model, final_path)

    # Save training log
    log_path = os.path.join(run_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)

    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best validation accuracy: {best_accuracy*100:.2f}%")
    print(f"Models saved to: {run_dir}")
    print("="*60)

    return run_dir, best_accuracy


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning on TextVQA")
    parser.add_argument("--data_dir", type=str, default="textvqa_data/data")
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--use_4bit", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    config = TrainingConfig(
        model_name=args.model_name,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        use_4bit=args.use_4bit,
        seed=args.seed,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
    )

    train(config)


if __name__ == "__main__":
    main()
