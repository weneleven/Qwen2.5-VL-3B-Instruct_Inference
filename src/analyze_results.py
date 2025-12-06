"""
Results Visualization and Error Analysis Module
Provides comprehensive analysis of model predictions
"""

import os
import sys
import json
import argparse
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import re

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import normalize_answer, textvqa_accuracy


def load_predictions(file_path: str) -> List[Dict]:
    """Load predictions from JSON file"""
    with open(file_path, "r") as f:
        return json.load(f)


def categorize_error(prediction: str, ground_truths: List[str], ocr_tokens: List[str]) -> str:
    """
    Categorize the type of error

    Categories:
    - correct: Prediction matches ground truth
    - ocr_partial: Prediction partially matches OCR tokens
    - ocr_miss: Answer is in OCR but model missed it
    - reasoning_error: Model saw text but reasoned incorrectly
    - format_error: Answer is correct but wrong format (e.g., "5" vs "five")
    - hallucination: Model generated text not in image
    - other: Other errors
    """
    pred_norm = normalize_answer(prediction)
    gt_norms = [normalize_answer(gt) for gt in ground_truths]
    ocr_norms = [normalize_answer(tok) for tok in ocr_tokens]

    # Check if correct
    if pred_norm in gt_norms:
        return "correct"

    # Check for partial match (substring)
    for gt in gt_norms:
        if pred_norm in gt or gt in pred_norm:
            return "format_error"

    # Check if answer should come from OCR
    gt_in_ocr = any(gt in " ".join(ocr_norms) for gt in gt_norms)
    pred_in_ocr = pred_norm in " ".join(ocr_norms) or any(pred_norm in tok for tok in ocr_norms)

    if gt_in_ocr and not pred_in_ocr:
        return "ocr_miss"

    if pred_in_ocr and gt_in_ocr:
        return "reasoning_error"

    if not pred_in_ocr and ocr_tokens:
        return "hallucination"

    return "other"


def analyze_errors(results: List[Dict]) -> Dict:
    """
    Perform comprehensive error analysis

    Returns:
        Dictionary with error statistics and examples
    """
    error_counts = Counter()
    error_examples = defaultdict(list)

    correct_count = 0
    total_count = len(results)

    for result in results:
        pred = result["prediction"]
        gts = result["ground_truths"]
        ocr = result.get("ocr_tokens", [])

        # Calculate accuracy
        acc = textvqa_accuracy(pred, gts)
        if acc > 0.5:
            correct_count += 1
            error_type = "correct"
        else:
            error_type = categorize_error(pred, gts, ocr)

        error_counts[error_type] += 1

        # Store examples (max 5 per category)
        if len(error_examples[error_type]) < 5:
            error_examples[error_type].append({
                "question": result["question"],
                "prediction": pred,
                "ground_truths": gts[:3],  # First 3 answers
                "ocr_tokens": ocr[:5] if ocr else [],
            })

    analysis = {
        "total_samples": total_count,
        "correct_count": correct_count,
        "accuracy": correct_count / total_count if total_count > 0 else 0,
        "error_distribution": dict(error_counts),
        "error_examples": dict(error_examples),
    }

    return analysis


def analyze_question_types(results: List[Dict]) -> Dict:
    """Analyze performance by question type"""
    # Common question patterns
    patterns = {
        "what": r"^what\s",
        "how many": r"^how many\s",
        "what is the name": r"what is the name",
        "what is the number": r"what is the number|what number",
        "what is the brand": r"what (?:is the )?brand",
        "what is the time": r"what (?:is the )?time",
        "what is the date": r"what (?:is the )?date",
        "what is the price": r"what (?:is the )?price",
        "what color": r"what color",
        "which": r"^which\s",
        "where": r"^where\s",
        "who": r"^who\s",
    }

    type_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    for result in results:
        question = result["question"].lower()
        pred = result["prediction"]
        gts = result["ground_truths"]

        acc = textvqa_accuracy(pred, gts)
        is_correct = acc > 0.5

        # Categorize question
        categorized = False
        for qtype, pattern in patterns.items():
            if re.search(pattern, question):
                type_stats[qtype]["total"] += 1
                if is_correct:
                    type_stats[qtype]["correct"] += 1
                categorized = True
                break

        if not categorized:
            type_stats["other"]["total"] += 1
            if is_correct:
                type_stats["other"]["correct"] += 1

    # Calculate accuracy per type
    for qtype in type_stats:
        total = type_stats[qtype]["total"]
        correct = type_stats[qtype]["correct"]
        type_stats[qtype]["accuracy"] = correct / total if total > 0 else 0

    return dict(type_stats)


def analyze_answer_length(results: List[Dict]) -> Dict:
    """Analyze performance by answer length"""
    length_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    for result in results:
        pred = result["prediction"]
        gts = result["ground_truths"]

        # Use most common answer length
        if gts:
            avg_len = sum(len(gt.split()) for gt in gts) / len(gts)
            if avg_len <= 1:
                length_cat = "single_word"
            elif avg_len <= 3:
                length_cat = "short_phrase"
            else:
                length_cat = "long_phrase"
        else:
            length_cat = "unknown"

        acc = textvqa_accuracy(pred, gts)
        is_correct = acc > 0.5

        length_stats[length_cat]["total"] += 1
        if is_correct:
            length_stats[length_cat]["correct"] += 1

    # Calculate accuracy
    for cat in length_stats:
        total = length_stats[cat]["total"]
        correct = length_stats[cat]["correct"]
        length_stats[cat]["accuracy"] = correct / total if total > 0 else 0

    return dict(length_stats)


def compare_models(
    zeroshot_results: List[Dict],
    finetuned_results: List[Dict]
) -> Dict:
    """Compare zero-shot and fine-tuned model performance"""
    comparison = {
        "zeroshot": {"correct": 0, "total": len(zeroshot_results)},
        "finetuned": {"correct": 0, "total": len(finetuned_results)},
        "improvements": [],
        "regressions": [],
    }

    # Build lookup by question_id
    zeroshot_by_qid = {r["question_id"]: r for r in zeroshot_results}
    finetuned_by_qid = {r["question_id"]: r for r in finetuned_results}

    common_qids = set(zeroshot_by_qid.keys()) & set(finetuned_by_qid.keys())

    for qid in common_qids:
        zs_result = zeroshot_by_qid[qid]
        ft_result = finetuned_by_qid[qid]

        zs_acc = textvqa_accuracy(zs_result["prediction"], zs_result["ground_truths"])
        ft_acc = textvqa_accuracy(ft_result["prediction"], ft_result["ground_truths"])

        if zs_acc > 0.5:
            comparison["zeroshot"]["correct"] += 1
        if ft_acc > 0.5:
            comparison["finetuned"]["correct"] += 1

        # Track improvements and regressions
        if ft_acc > zs_acc and len(comparison["improvements"]) < 10:
            comparison["improvements"].append({
                "question": zs_result["question"],
                "zeroshot_pred": zs_result["prediction"],
                "finetuned_pred": ft_result["prediction"],
                "ground_truths": zs_result["ground_truths"][:3],
            })
        elif ft_acc < zs_acc and len(comparison["regressions"]) < 10:
            comparison["regressions"].append({
                "question": zs_result["question"],
                "zeroshot_pred": zs_result["prediction"],
                "finetuned_pred": ft_result["prediction"],
                "ground_truths": zs_result["ground_truths"][:3],
            })

    # Calculate overall stats
    comparison["zeroshot"]["accuracy"] = (
        comparison["zeroshot"]["correct"] / len(common_qids) if common_qids else 0
    )
    comparison["finetuned"]["accuracy"] = (
        comparison["finetuned"]["correct"] / len(common_qids) if common_qids else 0
    )
    comparison["improvement"] = (
        comparison["finetuned"]["accuracy"] - comparison["zeroshot"]["accuracy"]
    )
    comparison["num_compared"] = len(common_qids)

    return comparison


def generate_report(
    analysis: Dict,
    question_analysis: Dict,
    length_analysis: Dict,
    output_path: str,
    model_name: str = "Model"
):
    """Generate a comprehensive analysis report"""
    report = []
    report.append("=" * 70)
    report.append(f"TextVQA Error Analysis Report - {model_name}")
    report.append("=" * 70)

    # Overall Statistics
    report.append("\n## Overall Statistics")
    report.append("-" * 40)
    report.append(f"Total Samples: {analysis['total_samples']}")
    report.append(f"Correct: {analysis['correct_count']}")
    report.append(f"Accuracy: {analysis['accuracy']*100:.2f}%")

    # Error Distribution
    report.append("\n## Error Distribution")
    report.append("-" * 40)
    for error_type, count in sorted(
        analysis["error_distribution"].items(),
        key=lambda x: x[1],
        reverse=True
    ):
        pct = count / analysis["total_samples"] * 100
        report.append(f"  {error_type:20s}: {count:5d} ({pct:5.1f}%)")

    # Question Type Analysis
    report.append("\n## Performance by Question Type")
    report.append("-" * 40)
    for qtype, stats in sorted(
        question_analysis.items(),
        key=lambda x: x[1]["total"],
        reverse=True
    ):
        acc = stats["accuracy"] * 100
        report.append(f"  {qtype:20s}: {stats['correct']:4d}/{stats['total']:4d} ({acc:5.1f}%)")

    # Answer Length Analysis
    report.append("\n## Performance by Answer Length")
    report.append("-" * 40)
    for cat, stats in length_analysis.items():
        acc = stats["accuracy"] * 100
        report.append(f"  {cat:20s}: {stats['correct']:4d}/{stats['total']:4d} ({acc:5.1f}%)")

    # Error Examples
    report.append("\n## Error Examples")
    report.append("-" * 40)
    for error_type, examples in analysis["error_examples"].items():
        if error_type == "correct":
            continue
        report.append(f"\n### {error_type.upper()}")
        for i, ex in enumerate(examples[:3], 1):
            report.append(f"\n  Example {i}:")
            report.append(f"    Question: {ex['question']}")
            report.append(f"    Prediction: {ex['prediction']}")
            report.append(f"    Ground Truth: {ex['ground_truths']}")
            if ex['ocr_tokens']:
                report.append(f"    OCR Tokens: {ex['ocr_tokens']}")

    report.append("\n" + "=" * 70)

    # Write report
    report_text = "\n".join(report)
    with open(output_path, "w") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nReport saved to: {output_path}")

    return report_text


def main():
    parser = argparse.ArgumentParser(description="Analyze TextVQA predictions")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions JSON file")
    parser.add_argument("--predictions_compare", type=str, default=None,
                        help="Path to second predictions file for comparison")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Output directory for analysis")
    parser.add_argument("--model_name", type=str, default="Model",
                        help="Model name for report")

    args = parser.parse_args()

    print("Loading predictions...")
    results = load_predictions(args.predictions)

    print("Analyzing errors...")
    error_analysis = analyze_errors(results)

    print("Analyzing question types...")
    question_analysis = analyze_question_types(results)

    print("Analyzing answer lengths...")
    length_analysis = analyze_answer_length(results)

    # Generate report
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, f"analysis_report_{args.model_name}.txt")
    generate_report(
        error_analysis,
        question_analysis,
        length_analysis,
        report_path,
        args.model_name
    )

    # Save detailed analysis as JSON
    analysis_path = os.path.join(args.output_dir, f"analysis_detailed_{args.model_name}.json")
    full_analysis = {
        "error_analysis": error_analysis,
        "question_type_analysis": question_analysis,
        "answer_length_analysis": length_analysis,
    }
    with open(analysis_path, "w") as f:
        json.dump(full_analysis, f, indent=2)
    print(f"Detailed analysis saved to: {analysis_path}")

    # Compare models if second predictions provided
    if args.predictions_compare:
        print("\nComparing models...")
        results_compare = load_predictions(args.predictions_compare)
        comparison = compare_models(results, results_compare)

        comparison_path = os.path.join(args.output_dir, "model_comparison.json")
        with open(comparison_path, "w") as f:
            json.dump(comparison, f, indent=2)

        print("\n" + "=" * 50)
        print("Model Comparison")
        print("=" * 50)
        print(f"Zero-shot Accuracy: {comparison['zeroshot']['accuracy']*100:.2f}%")
        print(f"Fine-tuned Accuracy: {comparison['finetuned']['accuracy']*100:.2f}%")
        print(f"Improvement: {comparison['improvement']*100:+.2f}%")
        print(f"Samples compared: {comparison['num_compared']}")
        print(f"\nComparison saved to: {comparison_path}")


if __name__ == "__main__":
    main()
