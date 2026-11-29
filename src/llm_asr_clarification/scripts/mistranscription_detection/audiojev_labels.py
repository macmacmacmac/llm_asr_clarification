"""
Score every GT segment of a meeting with AudioJev: given the audio clip and the
ASR (beam 1) text, ask whether the audio says that text.

Output (one pickle per meeting): artifacts/audiojev_<noise_mode>.pkl, a DataFrame with
    idx, start, end, gt_text, asr_text, audio_clip (float32 @ 16 kHz), p_yes, p_no
p_yes = P(audio says the ASR text); p_no = 1 - p_yes is the mistranscription probability.

Noise reproduction (--noise-mode full):
    generate_diarized_gt_segments.py --add-noise seeded np.random ONCE (seed 47) and then
    drew one full-waveform noise vector per meeting, in DATASET_PATH.iterdir() order.
    We replay exactly that: same seed, same iterdir order, same draw per meeting, same
    float64 -> float32 cast. Meetings are therefore always walked in iterdir order and the
    noise is drawn for every meeting (even ones we skip) so the RNG stays in sync.

Play a clip in a notebook:
    df = pd.read_pickle(".../artifacts/audiojev_full.pkl")
    from IPython.display import Audio; Audio(df.loc[0, "audio_clip"], rate=16_000)
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from llm_asr_clarification import get_logger
from llm_asr_clarification.utils import extract_timestamps


SAMPLING_RATE = 16_000
MIN_SAMPLES = 400   # AudioJev rejects clips shorter than 25 ms

BEAM_RESULTS_FILE = {
    "none": "beam_results.json",
    "full": "beam_results_noise.json",
}

QUESTION_TEMPLATE = 'Does the audio say the following: "{text}"?'
CRITERIA = {
    "true": "Yes, the audio says this text",
    "false": "No, the audio does not say this text",
}


def load_gt_timestamps(gt_transcript_path: Path) -> list[tuple[float, float]]:
    with open(gt_transcript_path, "r") as f:
        lines = f.read().strip().split("\n")
    return [extract_timestamps(line) for line in lines]


def load_mix_waveform(audio_folder: Path, add_noise: bool) -> np.ndarray:
    """Mirror generate_diarized_gt_segments.py exactly (read -> mono -> noise -> float32)."""
    mix_file_path = next(f for f in audio_folder.rglob("*.wav") if "Mix-Headset" in f.name)
    waveform, sr = sf.read(mix_file_path)
    assert sr == SAMPLING_RATE, f"Expected {SAMPLING_RATE} Hz, got {sr} for {mix_file_path}"

    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)

    if add_noise:
        waveform = waveform + np.random.normal(loc=0.0, scale=0.002, size=waveform.shape)

    return waveform.astype("float32")


def run(args_list=None):

    # ┌───────────────────────────────────────────────┐
    # │                 HOUSEKEEPING                  │
    # └───────────────────────────────────────────────┘
    exp_name = os.path.basename(__file__)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=str, default="./shared/datasets/amicorpus/train")
    parser.add_argument("--meeting-name", type=str, default="",
                        help="Only score this meeting (earlier meetings are still walked to replay the noise RNG).")
    parser.add_argument("--noise-mode", type=str, default="full", choices=list(BEAM_RESULTS_FILE))
    parser.add_argument("--noise-seed", type=int, default=47)
    parser.add_argument("--audiojev-model", type=str, default="shlv/AudioJev")
    parser.add_argument("--max-prompt-tokens", type=int, default=8192,
                        help="AudioJev prompt budget (audio ~25 tokens/s + question). Library default 4096 fits only ~160 s.")
    args, _ = parser.parse_known_args(args_list)

    DATASET_PATH = Path(args.dataset_path)
    ADD_NOISE = args.noise_mode == "full"

    logger = get_logger(exp_name)
    logger.info(f"{'='*100}\n\t\t\t\tRunning script: {exp_name}\n{'='*100}")
    received_args_log = "".join([f"|---> {arg}: {value}\n" for arg, value in vars(args).items()])
    logger.info(f"Received the following arguments:\n{received_args_log}")

    # Same seeding as the transcription script (set once, before any meeting)
    np.random.seed(args.noise_seed)

    # Same order as the transcription script: raw iterdir(), NOT sorted
    meeting_folders = [f for f in DATASET_PATH.iterdir() if f.is_dir()]
    logger.info(f"Meeting order (iterdir): {[f.name for f in meeting_folders]}")
    if args.meeting_name and args.meeting_name not in {f.name for f in meeting_folders}:
        raise ValueError(f"Meeting {args.meeting_name} not found in {DATASET_PATH}")

    # ┌───────────────────────────────────────────────┐
    # │                 LOAD MODEL                    │
    # └───────────────────────────────────────────────┘
    from audiojev_inference import AudioJev, AudioInput, Noul
    logger.info(f"Loading AudioJev: {args.audiojev_model}...")
    # Audio costs ~25 tokens/s; the 4096 default overflows past ~160 s and validation has GT segments up to ~290 s.
    # (AudioJev's feature extractor itself caps audio at 300 s.)
    audiojev = AudioJev(args.audiojev_model, device="cuda:0", max_prompt_tokens=args.max_prompt_tokens)

    with logging_redirect_tqdm(loggers=[logger]):
        for meeting_folder in tqdm(meeting_folders, position=0, leave=True, desc="Meetings"):

            # Always draw this meeting's noise so the RNG stays aligned with the original run
            waveform = load_mix_waveform(meeting_folder / "audio", ADD_NOISE)

            if args.meeting_name and meeting_folder.name != args.meeting_name:
                continue

            logger.info(f"Processing meeting: {meeting_folder.name}")

            timestamps = load_gt_timestamps(meeting_folder / "transcripts" / "parsed_diarized_gt.txt")
            with open(meeting_folder / "artifacts" / BEAM_RESULTS_FILE[args.noise_mode], "r") as f:
                beam_results = json.load(f)
            assert len(timestamps) == len(beam_results), (
                f"Row mismatch: {len(timestamps)} GT lines vs {len(beam_results)} beam results"
            )

            rows = []
            for idx, ((start, end), beams) in enumerate(
                tqdm(list(zip(timestamps, beam_results)), desc="Segments", position=1, leave=False, mininterval=1.0)
            ):
                # Same slicing as the transcription script
                chunk = waveform[int(start * SAMPLING_RATE): int(end * SAMPLING_RATE)]
                asr_text = beams["beam_1"]["text"].strip()

                p_yes = np.nan
                if len(chunk) >= MIN_SAMPLES:
                    question = Noul(
                        instructions=QUESTION_TEMPLATE.format(text=asr_text),
                        criteria=CRITERIA,
                    )
                    try:
                        result = audiojev.system_one(
                            state=AudioInput(waveform=chunk, sample_rate=SAMPLING_RATE),
                            questions={"says_text": question},
                        )
                        p_yes = result["answers"]["says_text"]["noul"]
                    except ValueError as e:
                        # e.g. prompt still over --max-prompt-tokens: leave NaN rather than kill the whole split
                        logger.warning(f"{meeting_folder.name} line {idx} ({end - start:.1f} s) not scored: {e}")

                rows.append({
                    "idx": idx,
                    "start": start,
                    "end": end,
                    "gt_text": beams["gt"],
                    "asr_text": asr_text,
                    "audio_clip": chunk,
                    "p_yes": p_yes,
                    "p_no": 1.0 - p_yes,
                })

            df = pd.DataFrame(rows)
            out_path = meeting_folder / "artifacts" / f"audiojev_{args.noise_mode}.pkl"
            df.to_pickle(out_path)
            logger.info(
                f"Saved {len(df)} rows ({df['p_yes'].isna().sum()} unscored: too short or too long) to {out_path}\n\n"
            )

            # Start simple: only the first (or requested) meeting. Remove to process the whole split —
            # the noise RNG stays in sync because every meeting draws its noise above.
            # break
