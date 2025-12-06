"""
Main entry point for TextVQA experiments
Provides a unified interface for all tasks
"""

import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="TextVQA Visual Question Answering with VLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Zero-shot evaluation on validation set (quick test with 100 samples)
    python run.py zeroshot --max_samples 100

    # Zero-shot evaluation on full validation set
    python run.py zeroshot --split validation

    # LoRA fine-tuning (quick test with 1000 samples)
    python run.py train --max_train_samples 1000 --num_epochs 1

    # Full training
    python run.py train --num_epochs 3

    # Evaluate fine-tuned model
    python run.py evaluate --lora_path checkpoints/run_xxx/best_model

    # Analyze results
    python run.py analyze --predictions outputs/predictions_xxx.json

    # Compare zero-shot vs fine-tuned
    python run.py analyze --predictions outputs/predictions_zeroshot.json \\
                          --predictions_compare outputs/predictions_finetuned.json
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Zero-shot evaluation
    zeroshot_parser = subparsers.add_parser("zeroshot", help="Run zero-shot evaluation")
    zeroshot_parser.add_argument("--data_dir", type=str, default="textvqa_data/data")
    zeroshot_parser.add_argument("--split", type=str, default="validation",
                                 choices=["validation", "test"])
    zeroshot_parser.add_argument("--model_name", type=str, default="Qwen2.5-VL-3B-Instruct")
    zeroshot_parser.add_argument("--max_samples", type=int, default=None)
    zeroshot_parser.add_argument("--output_dir", type=str, default="outputs")
    zeroshot_parser.add_argument("--no_4bit", action="store_true")

    # Training
    train_parser = subparsers.add_parser("train", help="Fine-tune with LoRA")
    train_parser.add_argument("--data_dir", type=str, default="textvqa_data/data")
    train_parser.add_argument("--output_dir", type=str, default="checkpoints")
    train_parser.add_argument("--model_name", type=str, default="Qwen2.5-VL-3B-Instruct")
    train_parser.add_argument("--num_epochs", type=int, default=3)
    train_parser.add_argument("--batch_size", type=int, default=2)
    train_parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    train_parser.add_argument("--learning_rate", type=float, default=2e-4)
    train_parser.add_argument("--lora_r", type=int, default=16)
    train_parser.add_argument("--lora_alpha", type=int, default=32)
    train_parser.add_argument("--max_train_samples", type=int, default=None)
    train_parser.add_argument("--max_val_samples", type=int, default=500)
    train_parser.add_argument("--eval_steps", type=int, default=500)
    train_parser.add_argument("--no_4bit", action="store_true")

    # Evaluate fine-tuned model
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate fine-tuned model")
    eval_parser.add_argument("--data_dir", type=str, default="textvqa_data/data")
    eval_parser.add_argument("--split", type=str, default="validation",
                             choices=["validation", "test"])
    eval_parser.add_argument("--model_name", type=str, default="Qwen2.5-VL-3B-Instruct")
    eval_parser.add_argument("--lora_path", type=str, required=True)
    eval_parser.add_argument("--max_samples", type=int, default=None)
    eval_parser.add_argument("--output_dir", type=str, default="outputs")
    eval_parser.add_argument("--no_4bit", action="store_true")

    # Analyze results
    analyze_parser = subparsers.add_parser("analyze", help="Analyze predictions")
    analyze_parser.add_argument("--predictions", type=str, required=True)
    analyze_parser.add_argument("--predictions_compare", type=str, default=None)
    analyze_parser.add_argument("--output_dir", type=str, default="outputs")
    analyze_parser.add_argument("--model_name", type=str, default="Model")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "zeroshot":
        from src.evaluate_zeroshot import main as zeroshot_main
        sys.argv = [
            "evaluate_zeroshot.py",
            "--data_dir", args.data_dir,
            "--split", args.split,
            "--model_name", args.model_name,
            "--output_dir", args.output_dir,
        ]
        if args.max_samples:
            sys.argv.extend(["--max_samples", str(args.max_samples)])
        if not args.no_4bit:
            sys.argv.append("--use_4bit")
        zeroshot_main()

    elif args.command == "train":
        from src.train_lora import main as train_main
        sys.argv = [
            "train_lora.py",
            "--data_dir", args.data_dir,
            "--output_dir", args.output_dir,
            "--model_name", args.model_name,
            "--num_epochs", str(args.num_epochs),
            "--batch_size", str(args.batch_size),
            "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
            "--learning_rate", str(args.learning_rate),
            "--lora_r", str(args.lora_r),
            "--lora_alpha", str(args.lora_alpha),
            "--max_val_samples", str(args.max_val_samples),
            "--eval_steps", str(args.eval_steps),
        ]
        if args.max_train_samples:
            sys.argv.extend(["--max_train_samples", str(args.max_train_samples)])
        if not args.no_4bit:
            sys.argv.append("--use_4bit")
        train_main()

    elif args.command == "evaluate":
        from src.evaluate_finetuned import main as eval_main
        sys.argv = [
            "evaluate_finetuned.py",
            "--data_dir", args.data_dir,
            "--split", args.split,
            "--model_name", args.model_name,
            "--lora_path", args.lora_path,
            "--output_dir", args.output_dir,
        ]
        if args.max_samples:
            sys.argv.extend(["--max_samples", str(args.max_samples)])
        if not args.no_4bit:
            sys.argv.append("--use_4bit")
        eval_main()

    elif args.command == "analyze":
        from src.analyze_results import main as analyze_main
        sys.argv = [
            "analyze_results.py",
            "--predictions", args.predictions,
            "--output_dir", args.output_dir,
            "--model_name", args.model_name,
        ]
        if args.predictions_compare:
            sys.argv.extend(["--predictions_compare", args.predictions_compare])
        analyze_main()


if __name__ == "__main__":
    main()
