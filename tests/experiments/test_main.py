"""Training and evaluating with each experiment's main.py."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RELATIONS = "--embed_mode BiomedBERT_base --dropout 0.3"
PROBING = "--embed_mode PubMedBERT_base --dropout 0 --sentence_wise_splits --fold 0"
MULTI = "--exp_setting multi_class --eval_metric macro"
BINARY = "--exp_setting binary --eval_metric micro"
CONTEXT = "--aggregation ent_context_ent_context"
RUNS = {
    "relation_detection": [
        f"{RELATIONS} {MULTI} --model_id 1 --aggregation atlop_context_vector",
        f"{RELATIONS} {BINARY} --model_id 2 --projection_dimension 16 {CONTEXT}",
    ],
    "embedding_learning": [
        f"{RELATIONS} --model_id 1 {CONTEXT}",
        f"{RELATIONS} --model_id 2 {CONTEXT}",
    ],
    "relation_detection/probing": [
        f"{PROBING} {MULTI} --model_id 1 --encoding_layer 11 {CONTEXT}",
        f"{PROBING} {BINARY} --model_id 4 --encoding_layer 5 {CONTEXT}",
        f"{PROBING} {BINARY} --model_id 5 --attention_head 7 --aggregation "
        "head_specific",
    ],
}


@pytest.mark.parametrize(
    ("part", "options"), [(part, run) for part, runs in RUNS.items() for run in runs]
)
def test_training_is_reproducible(run_script, dataset, tmp_path, part, options):
    if part.endswith("probing"):
        data = ["--dataset_path", dataset]
    else:
        splits = ("train", "dev", "test")
        data = [x for s in splits for x in (f"--dataset_path_{s}", dataset)]
    results = []
    for name in ("first", "second"):
        # The folder structure that explore_results.py expects
        folder = f"results/rett/model/exp/bert/setting/metric/{name}/"
        run_script(
            f"{part}/main.py",
            *data,
            *options.split(),
            *("--do_train", "--do_eval", "--epoch", 2, "--batch_size", 7),
            *("--lr", 0.001, "--seed", 3, "--output_dir", folder),
            *("--output_file", "run"),
        )
        (saved,) = (tmp_path / folder).rglob("run.txt")
        results.append(saved.read_text())
    assert results[0] == results[1]
    header, *epochs, best = results[0].splitlines()
    assert header.startswith("# epoch") and len(epochs) == 2
    assert best.startswith("best test results")

    if part != "embedding_learning":
        paths = ("--saved_models_path", "results/", "--output_path", "")
        run_script(f"{part}/explore_results.py", *paths)
        overall = json.loads((tmp_path / "overall_results.json").read_text())
        scores = overall["rett"]["model"]["exp"]["bert"]["setting"]["metric"]["first"]
        assert scores["f1"] == [float(re.search(r"f1: ([\d.]+)", best)[1])]


@pytest.mark.parametrize("part", RUNS)
def test_run_scripts_pass_known_arguments(part):
    command = [sys.executable, str(ROOT / part / "main.py"), "--help"]
    usage = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    known = set(re.findall(r"--\w+", usage))
    scripts = list((ROOT / part / "run_scripts").glob("*.sh"))
    assert scripts
    for script in scripts:
        lines = [ln for ln in script.read_text().splitlines() if "main.py" in ln]
        assert lines
        assert set(re.findall(r"--\w+", " ".join(lines))) <= known, script.name
