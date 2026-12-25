#!/usr/bin/env python3
"""CPU-only parity check for Video-MME prompts and scoring against the old vendored copy.

Reads the pre-cleanup vendored task files from git history (no full checkout) and
compares them with the pinned upstream lmms-eval checkout.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import yaml

OLD_VENDORED_COMMIT = "f068a46c50854a6f8173af66b812e708f3400f10"
PINNED_LMMS_EVAL_COMMIT = "1516dba25ca9093c8f59e90a58ac29a45861a154"
TASK_REL_DIR = "lmms_eval/tasks/videomme"
OLD_TASK_REL_DIR = "lmms-eval/lmms_eval/tasks/videomme"


def _install_import_stubs():
    """Stub heavy/optional imports used by lmms_eval task utils but unused here."""
    for name in ("cv2", "datasets", "numpy", "loguru"):
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        if name == "datasets":
            module.Dataset = object
        elif name == "loguru":
            logger = types.SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                debug=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )
            module.logger = logger
        sys.modules[name] = module


def _load_utils(module_path: Path, label: str):
    spec = importlib.util.spec_from_file_location(f"videomme_utils_{label}", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extract_old_videomme_files(repo: Path, commit: str, dest: Path):
    for name in ("utils.py", "videomme.yaml"):
        try:
            data = subprocess.check_output(
                ["git", "-C", str(repo), "show", f"{commit}:{OLD_TASK_REL_DIR}/{name}"],
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as exc:
            raise SystemExit(
                f"Failed to read {OLD_TASK_REL_DIR}/{name} at commit {commit} from {repo}: {exc}"
            ) from exc
        (dest / name).write_bytes(data)


def _read_task_config(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    safe_yaml = "\n".join(line for line in lines if "!function" not in line)
    return yaml.safe_load(safe_yaml)


def _check_pin_commit(lmms_eval_dir: Path, expected_commit: str):
    try:
        actual = subprocess.check_output(
            ["git", "-C", str(lmms_eval_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"{lmms_eval_dir} is not a git checkout; cannot verify pin commit {expected_commit}."
        ) from exc
    if actual != expected_commit:
        raise SystemExit(
            f"lmms-eval at {lmms_eval_dir} is at commit {actual}, expected pinned commit {expected_commit}."
        )


def _prompt_cases():
    return [
        {
            "question": "What is shown in the video?",
            "options": ["A. A cat", "B. A dog", "C. A bird", "D. A fish"],
        },
        {
            "question": "Which action happens second?",
            "options": ["A. Running", "B. Jumping", "C. Sitting", "D. Sleeping"],
        },
    ]


def _make_doc(index: int, answer: str):
    return {
        "question_id": f"q-{index}",
        "question": f"Question {index}?",
        "options": ["A. one", "B. two", "C. three", "D. four"],
        "answer": answer,
        "duration": "short",
        "domain": "Knowledge",
        "sub_category": "Humanity & History",
        "task_type": "Temporal Perception",
        "videoID": f"video-{index}",
    }


def _scorer_cases():
    return [
        ("exact_correct", "B", "B", "B", 1.0),
        ("exact_wrong", "A", "B", "A", 0.0),
        ("best_answer_prefix", "The best answer is B.", "B", "B", 1.0),
        ("answer_is_prefix", "The answer is C.", "C", "C", 1.0),
        ("sentence_with_letter", "I think the correct option is D.", "D", "D", 1.0),
        ("letter_with_period", "B.", "B", "B", 1.0),
        ("option_word", "Option B", "B", "B", 1.0),
        ("lowercase_letter", "b", "B", "", 0.0),
        ("answer_label_trap", "Answer: B", "B", "A", 0.0),
        ("first_matching_letter", "AB", "A", "A", 1.0),
        ("two_letters_sentence", "C and D are both possible", "C", "C", 1.0),
        ("correct_word_trap", "Correct answer: C", "D", "C", 0.0),
        ("empty_reply", "", "B", "", 0.0),
        ("whitespace_reply", "  \n ", "B", "", 0.0),
        (
            "long_reply_without_letter",
            "I cannot determine because the video is too blurry and lacks enough context to decide",
            "B",
            "",
            0.0,
        ),
    ]


def _check_prompts(old_utils, pin_utils, old_cfg, pin_cfg):
    old_kwargs = old_cfg["lmms_eval_specific_kwargs"]["qwen3_vl"]
    pin_kwargs = pin_cfg["lmms_eval_specific_kwargs"]["qwen3_vl"]
    assert old_kwargs == pin_kwargs, f"qwen3_vl kwargs differ: {old_kwargs} vs {pin_kwargs}"
    assert pin_kwargs["format"] == "qwen3_vl"

    expected_prefix = f"{pin_kwargs['pre_prompt']}"
    assert expected_prefix == "Question: "
    assert pin_kwargs["post_prompt"] == "Answer with the option letter only."

    count = 0
    for doc in _prompt_cases():
        old_text = old_utils.videomme_doc_to_text(doc, dict(old_kwargs))
        pin_text = pin_utils.videomme_doc_to_text(doc, dict(pin_kwargs))
        expected = (
            f"{pin_kwargs['pre_prompt']}{doc['question']}\nOptions:\n"
            + "\n".join(doc["options"])
            + f"\n{pin_kwargs['post_prompt']}"
        )
        assert old_text == pin_text == expected, (
            f"Qwen3-VL prompt mismatch for {doc['question']!r}:\nold={old_text!r}\npin={pin_text!r}"
        )
        count += 1

    old_default = old_cfg["lmms_eval_specific_kwargs"]["default"]
    pin_default = pin_cfg["lmms_eval_specific_kwargs"]["default"]
    assert old_default == pin_default, f"default kwargs differ: {old_default} vs {pin_default}"
    for doc in _prompt_cases():
        old_text = old_utils.videomme_doc_to_text(doc, dict(old_default))
        pin_text = pin_utils.videomme_doc_to_text(doc, dict(pin_default))
        assert old_text == pin_text, f"default prompt mismatch for {doc['question']!r}"
        count += 1
    return count


def _check_scorer(old_utils, pin_utils):
    results_old = []
    results_pin = []
    for index, (name, pred, answer, expected_pred, expected_score) in enumerate(_scorer_cases()):
        doc = _make_doc(index, answer)
        old_result = old_utils.videomme_process_results(doc, [pred])
        pin_result = pin_utils.videomme_process_results(doc, [pred])
        assert old_result == pin_result, f"process_results mismatch for {name}: {old_result} vs {pin_result}"

        old_dict = old_result["videomme_perception_score"]
        assert old_dict["pred_answer"] == expected_pred, (
            f"{name}: expected pred_answer={expected_pred!r}, got {old_dict['pred_answer']!r}"
        )
        assert old_dict["score"] == expected_score, (
            f"{name}: expected score={expected_score}, got {old_dict['score']}"
        )
        assert old_dict["answer"] == answer
        results_old.append(old_dict)
        results_pin.append(pin_result["videomme_perception_score"])

    expected_aggregate = 100.0 * sum(1 for r in results_old if r["pred_answer"] == r["answer"]) / len(results_old)
    old_aggregate = old_utils.videomme_aggregate_results(results_old)
    pin_aggregate = pin_utils.videomme_aggregate_results(results_pin)
    assert old_aggregate == pin_aggregate == expected_aggregate, (
        f"aggregate mismatch: old={old_aggregate}, pin={pin_aggregate}, expected={expected_aggregate}"
    )
    return len(results_old), old_aggregate


def main():
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resadapt-repo", type=Path, default=repo_root)
    parser.add_argument("--old-commit", default=OLD_VENDORED_COMMIT)
    parser.add_argument(
        "--lmms-eval-dir",
        type=Path,
        default=Path(os.environ.get("LMMS_EVAL_DIR", repo_root / "lmms-eval")),
    )
    parser.add_argument("--pin-commit", default=PINNED_LMMS_EVAL_COMMIT)
    args = parser.parse_args()

    _check_pin_commit(args.lmms_eval_dir, args.pin_commit)
    _install_import_stubs()

    pin_task_dir = args.lmms_eval_dir / TASK_REL_DIR
    pin_utils_path = pin_task_dir / "utils.py"
    pin_yaml_path = pin_task_dir / "videomme.yaml"
    if not pin_utils_path.is_file() or not pin_yaml_path.is_file():
        raise SystemExit(f"Pinned lmms-eval task files not found under {pin_task_dir}")

    with tempfile.TemporaryDirectory(prefix="videomme_consistency_") as tmp:
        old_task_dir = Path(tmp)
        _extract_old_videomme_files(args.resadapt_repo, args.old_commit, old_task_dir)

        old_utils = _load_utils(old_task_dir / "utils.py", "old")
        pin_utils = _load_utils(pin_utils_path, "pin")
        old_cfg = _read_task_config(old_task_dir / "videomme.yaml")
        pin_cfg = _read_task_config(pin_yaml_path)

    prompt_count = _check_prompts(old_utils, pin_utils, old_cfg, pin_cfg)
    scorer_count, aggregate = _check_scorer(old_utils, pin_utils)

    print(f"Old vendored commit: {args.old_commit}")
    print(f"Pinned lmms-eval commit: {args.pin_commit}")
    print(f"PASS: Video-MME Qwen3-VL prompt parity ({prompt_count} prompt cases)")
    print(f"PASS: Video-MME scorer parity ({scorer_count} cases, aggregate={aggregate:.2f})")


if __name__ == "__main__":
    main()
