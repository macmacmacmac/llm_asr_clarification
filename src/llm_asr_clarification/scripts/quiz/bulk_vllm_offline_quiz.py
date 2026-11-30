# ruff: noqa: BLE001 # Ignores usage of blind except blocks
"""
Determinism in vLLM Offline Batching:
This script guarantees 100% deterministic outputs across runs by addressing multiple sources of non-determinism:

1. OS Directory Iteration: 
   `os.scandir` is wrapped in `sorted()` to ensure all meeting folders are read and prompts are fed to vLLM in the exact same order.
2. Floating-Point Reductions in CUDA (FlashAttention / Marlin FP8): 
   By setting `max_num_seqs=1` in the LLM config, we force vLLM to process exactly one sequence at a time. 
   This entirely eliminates the floating-point non-associativity noise that occurs when parallel CUDA kernels perform reduction across 
   a dynamically changing batch of sequences.
3. Random Seeds:
   `seed=47` is strictly enforced in both the LLM engine initialization and the SamplingParams.

Note: By keeping `max_num_seqs=1`, we safely retain fast optimizations like CUDA graphs and chunked prefill because they execute deterministically on a batch size of 1. Prefix caching is the exception (below).

Prefix caching is OFF by default (since 2026-11-30). With it on, the same transcript gets different answers
depending on the other prompts in the job: how much of a prompt is reused from the cache, and so where chunked
prefill splits the rest, depends on what ran before it. run_quiz_repro_test.sh showed this (rf50 vs rf50rep:
167 of 360 answers the same) and that turning caching off fixes it (360 of 360 the same, across runs and groups).
Answering is about 3x slower without it. --prefix-caching turns it back on, but results then can't be compared
across jobs.
"""

import os
import json
import gc
import time
import argparse

import torch
from tqdm.auto import tqdm
from filelock import FileLock
from collections import defaultdict

from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
from vllm.sampling_params import StructuredOutputsParams

from llm_asr_clarification import get_logger
from llm_asr_clarification.constants.quiz_prompts import (
    VLLM_ANSWER_SYSTEM_PROMPT, VLLM_ANSWER_USER_PROMPT,
    VLLM_SCORER_SYSTEM_PROMPT, VLLM_SCORER_USER_PROMPT
)
from pydantic import BaseModel
from typing import Literal


# Pydantic Schemas for structured outputs
class AnswerResponse(BaseModel):
    answer: str

class ScoreResponse(BaseModel):
    score: Literal[0, 1]



def run(args_list=None):
    exp_name = os.path.basename(__file__)

    # Perform CLI Argument Parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--answering-model", type=str, default="Qwen/Qwen3-32B-FP8")
    parser.add_argument("--scoring-model", type=str, default="Qwen/Qwen3-32B-FP8")
    parser.add_argument("--ami-path", type=str, default="./shared/datasets/amicorpus")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--transcript-subdir", type=str, default="", help="Subfolder of transcripts/ holding the clarified files")
    parser.add_argument("--importance-detectors", nargs="+", default=["LSTM", "GT", "ALL"], help="Importance names in the file names (e.g. the --run-name given to pipelinev4)")
    parser.add_argument("--mistranscript-detectors", nargs="+", default=["RF", "GT", "ALL"])
    parser.add_argument("--score-op", type=str, choices=["add", "multiply"], default="add")
    parser.add_argument("--transcript-base", type=str, default="custom_transcript_gt_segments", help="Transcript the clarified files were built from (start of their file names)")
    parser.add_argument("--num-lines", nargs="+", default=["10", "20", "30", "40", "50"], help="Clarification sizes (N) to quiz")
    parser.add_argument("--diversity-weights", nargs="+", type=float, default=[0.0], help="Diversity weights (w) given to pipelinev4 --diversity-weight. 0 means no diversity suffix")
    parser.add_argument("--prefix-caching", action="store_true", default=False, help="Turn on vLLM prefix caching (about 3x faster answering). Off by default: with it on, a transcript's answers depend on the other prompts in the job, so scores can't be compared across jobs")

    args, _ = parser.parse_known_args(args_list)

    logger = get_logger(exp_name)
    logger.info(f"{'='*100}\n\t\t\t\tRunning script: {exp_name}\n{'='*100}")

    received_args_log = ""
    for arg, value in vars(args).items():
        received_args_log += f"|---> {arg}: {value}\n"
    logger.info(f"Received the following arguments:\n{received_args_log}")

    # Configurations
    splits = ["validation"]
    clarification_num_lines = args.num_lines
    importance_detectors = args.importance_detectors
    mistranscript_detectors = args.mistranscript_detectors
    op_suffix = "_mul" if args.score_op == "multiply" else ""

    versions = ["4"]

    configs = []
    for split in splits:
        for clar_num_line in clarification_num_lines:
            for imp_det in importance_detectors:
                for mis_det in mistranscript_detectors:
                    for div_weight in args.diversity_weights:
                        for version in versions:
                            imp_det_lower = imp_det.lower()
                            mis_det_lower = mis_det.lower()
                            # Must match diversity_suffix() in clarifications/pipelinev4.py
                            div_suffix = "" if div_weight == 0 else f"_div{div_weight:g}"
                            transcript_file = f"{args.transcript_base}_{mis_det_lower}_{imp_det_lower}_{clar_num_line}{op_suffix}{div_suffix}_clarify{version}"
                            configs.append({
                                "split": split,
                                "transcript_file": transcript_file
                            })
    
    logger.info(f"Total configurations to process: {len(configs)}")
    
    # -------------------------------------------------------------------------
    # PHASE 1: ANSWERING
    # -------------------------------------------------------------------------
    logger.info("\n" + "="*80 + "\nPHASE 1: ANSWERING\n" + "="*80)
    
    all_answer_messages = []
    answer_metadata = []
    
    for config in tqdm(configs, desc="Building Answering Prompts"):
        split = config["split"]
        transcript_file = config["transcript_file"]
        split_path = os.path.join(args.ami_path, split)
        
        if not os.path.exists(split_path):
            logger.warning(f"Unable to find folder: {split_path}")
            continue
            
        meeting_paths = sorted(entry.path for entry in os.scandir(split_path) if entry.is_dir())
        
        for meeting_path in meeting_paths:
            meeting_name = os.path.basename(meeting_path)
            if meeting_name == "EN2009d":
                logger.info("Skipping Meeting EN2009d as its too big for the vLLM model!")
                continue
                
            transcript_path = os.path.join(meeting_path, "transcripts", args.transcript_subdir, f"{transcript_file}.txt")
            quiz_path = os.path.join(meeting_path, "quiz", "vllm_quiz.json")

            # Open the transcript file
            try:
                with open(transcript_path, "r", encoding="utf-8") as f:
                    transcript_text = f.read()
            except FileNotFoundError:
                logger.warning(f"Unable to find the transcript at {transcript_path}")
                continue
            except OSError as e:
                logger.warning(f"OSError reading {transcript_path}: {e}")
                continue

            # Open the quiz file
            try:
                lock = FileLock(f"{quiz_path}.lock")
                with lock, open(quiz_path, "r", encoding="utf-8") as f:
                    quiz = json.loads(f.read())
            except FileNotFoundError:
                logger.warning(f"Unable to find the quiz at {quiz_path}")
                continue
            except json.JSONDecodeError as e:
                logger.warning(f"JSONDecodeError reading {quiz_path}: {e}")
                continue
            except OSError as e:
                logger.warning(f"OSError reading {quiz_path}: {e}")
                continue

            # Create Prompts for all quiz questions
            for q_idx, q in enumerate(quiz):
                all_answer_messages.append([
                    {"role": "system", "content": VLLM_ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": VLLM_ANSWER_USER_PROMPT.format(
                        transcript=transcript_text,
                        question=q["question"]
                    )}
                ])
                answer_metadata.append({
                    "quiz_path": quiz_path,
                    "q_idx": q_idx,
                    "transcript_file": transcript_file
                })

    # Proceed with answering questions using all prompts prepared
    if all_answer_messages:
        logger.info(f"Loading LLM for Answering ({args.answering_model})...")
        # Deterministic config: process one prompt at a time to eliminate batch-level non-determinism
        # Chunked prefill and CUDA graphs (enforce_eager=False) stay on for speed. Prefix caching is on
        # only with --prefix-caching (see the note at the top of this file).
        llm = LLM(
            model=args.answering_model,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=47,
            max_num_seqs=1,
            enable_prefix_caching=args.prefix_caching
        )
        
        sampling_params = SamplingParams(
            temperature=0.0, 
            seed=47, 
            max_tokens=4096, 
            structured_outputs=StructuredOutputsParams(json=json.dumps(AnswerResponse.model_json_schema()))
        )
        
        logger.info(f"Generating {len(all_answer_messages)} answers (Strictly Deterministic)...")
        start_time = time.time()
        outputs = llm.chat(
            messages=all_answer_messages,
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": False},
        )
        logger.info(f"Answer generation took {time.time() - start_time:.2f} seconds.")
        
        answers_by_quiz = defaultdict(list)
        for meta, output in zip(answer_metadata, outputs):
            try:
                response_text = output.outputs[0].text
                result = json.loads(response_text)
                ans = result.get("answer", "n/a")
            except (json.JSONDecodeError, KeyError, IndexError, AttributeError):
                logger.warning("Error Parsing JSON response for Answering")
                ans = "n/a"
                
            answer_field = f"answer_using_{meta['transcript_file']}"
            answers_by_quiz[meta["quiz_path"]].append((meta["q_idx"], answer_field, ans))
            
        logger.info(f"Writing answers back to {len(answers_by_quiz)} quiz files...")
        for quiz_path, results in tqdm(answers_by_quiz.items(), desc="Saving Answers"):
            try:
                lock = FileLock(f"{quiz_path}.lock")
                # Hold the lock across the read and the write, so parallel jobs can't overwrite each other's columns
                with lock:
                    with open(quiz_path, "r", encoding="utf-8") as f:
                        latest_quiz = json.loads(f.read())

                    for q_idx, answer_field, ans in results:
                        latest_quiz[q_idx][answer_field] = ans

                    with open(quiz_path, "w", encoding="utf-8") as f:
                        f.write(json.dumps(latest_quiz, indent=4))

            except Exception as e:
                logger.error(f"Failed writing {quiz_path}: {e}")
        # Gracefully destroy the vLLM instance
        logger.info("Destroying Answering LLM...")
        destroy_model_parallel()
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    else:
        logger.info("No answer prompts found.")


    # -------------------------------------------------------------------------
    # PHASE 2: SCORING
    # -------------------------------------------------------------------------
    logger.info("\n" + "="*80 + "\nPHASE 2: SCORING\n" + "="*80)
    
    all_score_messages = []
    score_metadata = []
    
    for config in tqdm(configs, desc="Building Scoring Prompts"):
        split = config["split"]
        transcript_file = config["transcript_file"]
        split_path = os.path.join(args.ami_path, split)
        
        if not os.path.exists(split_path):
            logger.warning(f"Unable to find folder: {split_path}")
            continue
            
        meeting_paths = sorted(entry.path for entry in os.scandir(split_path) if entry.is_dir())
        
        for meeting_path in meeting_paths:
            meeting_name = os.path.basename(meeting_path)
            if meeting_name == "EN2009d":
                logger.info("Skipping Meeting EN2009d as its too big for the vLLM model!")
                continue
                
            quiz_path = os.path.join(meeting_path, "quiz", "vllm_quiz.json")
            
            try:
                lock = FileLock(f"{quiz_path}.lock")
                with lock, open(quiz_path, "r", encoding="utf-8") as f:
                    quiz = json.loads(f.read())
            except FileNotFoundError:
                logger.warning(f"Unable to find the quiz at {quiz_path}")
                continue
            except json.JSONDecodeError as e:
                logger.warning(f"JSONDecodeError reading {quiz_path}: {e}")
                continue
            except OSError as e:
                logger.warning(f"OSError reading {quiz_path}: {e}")
                continue
                
            answer_field = f"answer_using_{transcript_file}"
            
            for q_idx, q in enumerate(quiz):
                if answer_field not in q:
                    logger.warning(f"Unable to find {answer_field} field in {q} for meeting {meeting_name}")
                    continue
                    
                all_score_messages.append([
                    {"role": "system", "content": VLLM_SCORER_SYSTEM_PROMPT},
                    {"role": "user", "content": VLLM_SCORER_USER_PROMPT.format(
                        question=q["question"],
                        correct_answer=q["correct_answer"],
                        predicted_answer=q[answer_field]
                    )}
                ])
                score_metadata.append({
                    "quiz_path": quiz_path,
                    "q_idx": q_idx,
                    "transcript_file": transcript_file
                })

    # Proceed with scoring quizzes using all prompts prepared
    if all_score_messages:
        logger.info(f"Loading LLM for Scoring ({args.scoring_model})...")
        # Deterministic config: process one prompt at a time to eliminate batch-level non-determinism
        # Chunked prefill and CUDA graphs (enforce_eager=False) stay on for speed. Prefix caching is on
        # only with --prefix-caching (see the note at the top of this file).
        llm = LLM(
            model=args.scoring_model,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=47,
            max_num_seqs=1,
            enable_prefix_caching=args.prefix_caching
        )
        
        sampling_params = SamplingParams(
            temperature=0.0, 
            seed=47, 
            max_tokens=64, 
            structured_outputs=StructuredOutputsParams(json=json.dumps(ScoreResponse.model_json_schema()))
        )
        
        
        logger.info(f"Generating {len(all_score_messages)} scores (Strictly Deterministic)...")
        start_time = time.time()
        outputs = llm.chat(
            messages=all_score_messages,
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": False},
        )
        logger.info(f"Score generation took {time.time() - start_time:.2f} seconds.")
        
        scores_by_quiz = defaultdict(list)
        for meta, output in zip(score_metadata, outputs):
            try:
                response_text = output.outputs[0].text
                result = json.loads(response_text)
                score = result.get("score", 0)
            except (json.JSONDecodeError, KeyError, IndexError, AttributeError):
                logger.warning("Error Parsing JSON response for Scoring")
                score = 0
                
            score_field = f"score_using_{meta['transcript_file']}"
            scores_by_quiz[meta["quiz_path"]].append((meta["q_idx"], score_field, score))
            
        logger.info(f"Writing scores back to {len(scores_by_quiz)} quiz files...")
        for quiz_path, results in tqdm(scores_by_quiz.items(), desc="Saving Scores"):
            try:
                lock = FileLock(f"{quiz_path}.lock")
                # Hold the lock across the read and the write, so parallel jobs can't overwrite each other's columns
                with lock:
                    with open(quiz_path, "r", encoding="utf-8") as f:
                        latest_quiz = json.loads(f.read())

                    for q_idx, score_field, s in results:
                        latest_quiz[q_idx][score_field] = s

                    with open(quiz_path, "w", encoding="utf-8") as f:
                        f.write(json.dumps(latest_quiz, indent=4))
            except Exception as e:
                logger.error(f"Failed writing {quiz_path}: {e}")

        logger.info("Destroying Scoring LLM...")
        destroy_model_parallel()
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    else:
        logger.info("No score prompts found.")

    logger.info("All tasks completed successfully!")
