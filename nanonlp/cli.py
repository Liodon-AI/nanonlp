"""
NanoNLP command-line interface.

Usage:
    nanonlp optimize --model meta-llama/Llama-3.2-3B \\
                     --hardware apple-m4-npu \\
                     --budget 2.5 \\
                     --calibration-data wikitext-2 \\
                     --output llama-3-mobile.mlpackage

    nanonlp list-targets
    nanonlp hardware-info apple-m4-npu
"""

from __future__ import annotations

import argparse
import logging
import sys


def _cmd_list_targets(args: argparse.Namespace) -> None:
    from nanonlp.hardware import list_hardware_targets
    targets = list_hardware_targets()
    print("Available hardware targets:")
    for t in targets:
        print(f"  {t}")


def _cmd_hardware_info(args: argparse.Namespace) -> None:
    from nanonlp.hardware import get_hardware_profile
    from nanonlp.exceptions import HardwareNotSupportedError
    try:
        profile = get_hardware_profile(args.target)
    except HardwareNotSupportedError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"{'Hardware:':<25} {profile.name}")
    print(f"{'Vendor:':<25} {profile.vendor}")
    print(f"{'NPU TOPS:':<25} {profile.npu_tops}")
    print(f"{'SIMD Width:':<25} {profile.simd_width} bits")
    print(f"{'Supported dtypes:':<25} {', '.join(profile.supported_dtypes)}")
    print(f"{'Max Model Size:':<25} {profile.max_model_size_gb} GB")
    print(f"{'Export Format:':<25} {profile.export_format}")
    print(f"{'Memory Bandwidth:':<25} {profile.npu_memory_bandwidth_gbps} GB/s")


def _cmd_optimize(args: argparse.Namespace) -> None:
    import nanonlp

    print(f"Loading model: {args.model}")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype="auto", trust_remote_code=True
        )
    except Exception as exc:
        print(f"Failed to load model '{args.model}': {exc}", file=sys.stderr)
        sys.exit(1)

    nano = nanonlp.optimize(
        model,
        target_hardware=args.hardware,
        memory_budget_gb=args.budget,
        calibration_data=args.calibration_data,
        tokenizer=tokenizer,
        max_perplexity_delta=args.max_perplexity_delta,
        verbose=True,
    )

    print(f"\nExporting to: {args.output}")
    out_path = nano.export(args.output, tokenizer=tokenizer)
    print(f"Export complete: {out_path}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        prog="nanonlp",
        description="Hardware-aware on-device optimization for HuggingFace models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list-targets
    p_list = subparsers.add_parser("list-targets", help="List all supported hardware targets.")
    p_list.set_defaults(func=_cmd_list_targets)

    # hardware-info
    p_hw = subparsers.add_parser("hardware-info", help="Show details for a hardware target.")
    p_hw.add_argument("target", help="Hardware target ID, e.g. 'apple-m4-npu'")
    p_hw.set_defaults(func=_cmd_hardware_info)

    # optimize
    p_opt = subparsers.add_parser("optimize", help="Optimize and export a model.")
    p_opt.add_argument("--model", required=True, help="HuggingFace model ID or local path.")
    p_opt.add_argument(
        "--hardware", required=True,
        help="Target hardware ID. Use 'list-targets' to see options."
    )
    p_opt.add_argument("--output", required=True, help="Output file path.")
    p_opt.add_argument(
        "--budget", type=float, default=None,
        help="Memory budget in GB (e.g. 2.5). Auto-tunes pruning to meet this."
    )
    p_opt.add_argument(
        "--calibration-data", default="wikitext-2",
        help="HuggingFace dataset name for calibration (default: wikitext-2)."
    )
    p_opt.add_argument(
        "--max-perplexity-delta", type=float, default=1.0,
        help="Safety valve: max allowed perplexity increase (default: 1.0)."
    )
    p_opt.set_defaults(func=_cmd_optimize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
