"""Train every model and build answer.csv from data/train.csv, val.csv and test.csv.

Steps (each is skipped when its output already exists in --work-dir, so a run can be resumed):
1. CatBoost, logistic regression and stacking on train.csv (CPU).
2. Dialogue rankers on USER-bge-m3, two runs: train + val half 0 and train + val half 1.
3. Qwen3-4B with LoRA, the same two runs.
4. cv.py: weights and thresholds tuned on out-of-sample val, then answer.csv.
"""

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# (seed, window length, trainable encoder layers); every config is trained once per val half.
RANKERS = ((93, 224, 10), (95, 288, 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/run"))
    parser.add_argument("--encoder", default="models/USER-bge-m3")
    parser.add_argument("--llm", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--llm-adapters", nargs=2, metavar=("FOLD0", "FOLD1"),
                        help="ready LoRA adapters (paths or Hugging Face ids) instead of training")
    parser.add_argument("--llm-epochs", default="1")
    parser.add_argument("--llm-seeds", nargs="+", type=int, default=[11],
                        help="one pair of fold models per seed; their probabilities are averaged")
    parser.add_argument("--llm-no-4bit", action="store_true",
                        help="LoRA in bf16 without bitsandbytes; use with a small model, e.g. Qwen/Qwen3-1.7B")
    parser.add_argument("--llm-token-budget", default="2048", help="tokens per LLM micro-batch; lower it on out-of-memory")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--skip-rankers", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()

    for split in ("train", "val", "test"):
        if not (args.data_dir / f"{split}.csv").is_file():
            parser.error(f"Missing input: {args.data_dir / f'{split}.csv'}")
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    data = ("--data-dir", args.data_dir)

    def run(script, *options, done=None):
        if done is not None and done.exists():
            print(f"skip {script}: {done} exists", flush=True)
            return
        print(f"run {script} {' '.join(map(str, options))}", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, options)], check=True)

    boosting, logistic, stacked = work / "boosting", work / "logistic", work / "stacked"
    run("tabular.py", *data, "--probability-dir", boosting, "--output", boosting / "answer.csv",
        done=boosting / "test.npy")
    run("logistic_scores.py", *data, "--probability-dir", logistic, "--output", logistic / "answer.csv",
        done=logistic / "test.npy")
    run("stack.py", *data, "--scores", boosting, "--scores", logistic,
        "--probability-dir", stacked, "--output", stacked / "answer.csv", done=stacked / "test.npy")

    models = []
    if not args.skip_rankers:
        folds = {0: [], 1: []}
        for seed, length, layers in RANKERS:
            for fold in (0, 1):
                directory = work / f"bge-{seed}-f{fold}"
                run("dialogue_ranker.py", *data, "--encoder", args.encoder, "--run-dir", directory,
                    "--epochs", "2", "--export-epoch", "2", "--length", length, "--seed", seed + fold,
                    "--trainable-layers", layers, "--token-budget", "3000", "--val-fold", fold,
                    done=directory / "test.npy")
                folds[fold].append(str(directory))
        models.append("bge=" + "+".join(folds[0]) + "," + "+".join(folds[1]))

    def blend(specs, output, name):
        run("cv.py", *data, "--stack-scores", stacked, *[option for spec in specs for option in ("--model", spec)],
            "--pool-mentions", "--correct-spelling", "--report", work / f"report{name}.json",
            "--errors", work / f"val_errors{name}.csv", "--output", output)
        run("validate_answer.py", "--test", args.data_dir / "test.csv", "--answer", output)

    if not args.skip_llm and models:
        # A complete answer without the LLM, in case the long LLM step fails.
        blend(models, work / "answer_no_llm.csv", "_no_llm")

    if not args.skip_llm:
        folds = {0: [], 1: []}
        for seed in args.llm_seeds:
            for fold in (0, 1):
                # The first seed keeps the original directory names, so earlier runs are reused.
                name = f"llm-f{fold}" if seed == 11 else f"llm-s{seed}-f{fold}"
                directory = work / name
                options = ["--model", args.llm, "--run-dir", directory, "--token-budget", args.llm_token_budget,
                           "--seed", seed]
                if not args.llm_no_4bit:
                    options.append("--load-4bit")
                if args.llm_adapters:
                    options += ["--adapter", args.llm_adapters[fold], "--skip-train"]
                else:
                    options += ["--val-fold", fold, "--epochs", args.llm_epochs]
                run("llm_scorer.py", *data, *options, done=directory / "test.npy")
                folds[fold].append(str(directory))
        models.append("llm=" + "+".join(folds[0]) + "," + "+".join(folds[1]))

    blend(models, args.output, "")


if __name__ == "__main__":
    main()
