"""End-to-end training and evaluation entry point for ADA-COVID.

Backward-compatible wrapper around ``ada_covid.cli``.

Usage:
    python main.py
    python main.py --source-path Source.txt --target-path Target.txt --num-iterations 20000
    python main.py evaluate --model outputs/run_.../ada_covid_inference_model.keras ...
"""

from ada_covid.cli import main

if __name__ == "__main__":
    main()
