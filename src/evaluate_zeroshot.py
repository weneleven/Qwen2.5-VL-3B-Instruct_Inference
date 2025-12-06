"""
Zero-shot Evaluation Script for TextVQA
Evaluates pretrained VLM directly on validation/test sets
"""

import os
import sys
import json
import argparse
from tqdm import tqdm
from datetime import datetime
import torch

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import TextVQADataset
from src.model import get_model_and_processor, get_generation_config
from src.metrics import compute_all_metrics, print_metrics


def run_inference(
    model,
    processor,
    dataset: TextVQADataset,
    batch_size: int = 1,
    max_samples: int = None,
    save_predictions: bool = True,
    output_dir: str = "outputs",
) -> dict:
    """
    Run inference on the dataset

    Args:
        model: The VLM model
        processor: The model processor
        dataset: TextVQA dataset
        batch_size: Batch size for inference
        max_samples: Maximum samples to evaluate
        save_predictions: Whether to save predictions to file
        output_dir: Directory to save outputs

    Returns:
        Dictionary with predictions and metrics
    """
    model.eval()
    predictions = []
    ground_truths = []
    results = []

    num_samples = min(len(dataset), max_samples) if max_samples else len(dataset)
    gen_config = get_generation_config()

    print(f"\nRunning inference on {num_samples} samples...")

    with torch.no_grad():
        for idx in tqdm(range(num_samples), desc="Evaluating"):
            sample = dataset[idx]
            image = sample["image"]
            question = sample["question"]
            answers = sample["answers"]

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

            # Process input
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

            # Move to device
            inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}

            # Generate
            output_ids = model.generate(
                **inputs,
                **gen_config,
            )

            # Decode prediction
            # Get only the generated tokens (after input)
            input_len = inputs["input_ids"].shape[1]
            generated_ids = output_ids[:, input_len:]
            prediction = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            predictions.append(prediction)
            ground_truths.append(answers)

            # Store result
            results.append({
                "image_id": str(sample["image_id"]),
                "question_id": int(sample["question_id"]),
                "question": question,
                "prediction": prediction,
                "ground_truths": list(answers) if hasattr(answers, 'tolist') else answers,
                "ocr_tokens": list(sample.get("ocr_tokens", [])) if hasattr(sample.get("ocr_tokens", []), 'tolist') else sample.get("ocr_tokens", []),
            })

            # Print progress every 100 samples
            if (idx + 1) % 100 == 0:
                current_metrics = compute_all_metrics(predictions, ground_truths)
                print(f"\n[{idx+1}/{num_samples}] Current Accuracy: {current_metrics['accuracy']*100:.2f}%")

    # Compute final metrics
    metrics = compute_all_metrics(predictions, ground_truths)

    # Save results
    if save_predictions:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save predictions
        predictions_file = os.path.join(output_dir, f"predictions_zeroshot_{timestamp}.json")
        with open(predictions_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nPredictions saved to: {predictions_file}")

        # Save metrics
        metrics_file = os.path.join(output_dir, f"metrics_zeroshot_{timestamp}.json")
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to: {metrics_file}")

    return {
        "predictions": predictions,
        "ground_truths": ground_truths,
        "results": results,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Zero-shot evaluation on TextVQA")
    parser.add_argument("--data_dir", type=str, default="textvqa_data/data",
                        help="Path to TextVQA data directory")
    parser.add_argument("--split", type=str, default="validation",
                        choices=["validation", "test"],
                        help="Dataset split to evaluate")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct",
                        help="Model name or path")
    parser.add_argument("--use_4bit", action="store_true", default=True,
                        help="Use 4-bit quantization")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to evaluate (for debugging)")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Output directory for results")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for inference")

    args = parser.parse_args()

    print("="*60)
    print("TextVQA Zero-shot Evaluation")
    print("="*60)
    print(f"Model: {args.model_name}")
    print(f"Split: {args.split}")
    print(f"4-bit quantization: {args.use_4bit}")
    print(f"Max samples: {args.max_samples or 'All'}")
    print("="*60)

    # Load model and processor
    print("\nLoading model...")
    model, processor = get_model_and_processor(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        use_lora=False,
    )

    # Load dataset
    print("\nLoading dataset...")
    dataset = TextVQADataset(
        data_dir=args.data_dir,
        split=args.split,
        max_samples=args.max_samples,
    )

    # Run evaluation
    results = run_inference(
        model=model,
        processor=processor,
        dataset=dataset,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )

    # Print final metrics
    print_metrics(results["metrics"], f"Zero-shot Evaluation Results ({args.split})")

    return results


if __name__ == "__main__":
    main()
