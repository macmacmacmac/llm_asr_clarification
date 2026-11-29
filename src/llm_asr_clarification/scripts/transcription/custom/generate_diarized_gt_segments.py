import os
import argparse
from llm_asr_clarification import get_logger
from pathlib import Path
import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import soundfile as sf
import ipdb
import transformers
from transformers import (
    AutoProcessor, AutoModelForSpeechSeq2Seq,
    AutoTokenizer, AutoModelForCausalLM, GenerationMixin
)
from speechbrain.inference.speaker import EncoderClassifier
import torch.nn.functional as F
from llm_asr_clarification.utils.diarization_utils import (
    extract_enrollment_embedding, get_headset_to_speaker_map
)
from llm_asr_clarification.utils import extract_timestamps
from llm_asr_clarification.utils.word_noise_utils import (
    load_meeting_words, get_segment_words, select_target_words, add_word_noise
)
import re
import json
import numpy as np

# Completely mute all warnings
transformers.logging.set_verbosity_error()


# Global Variables
SAMPLING_RATE = 16_000
LOSS_FN = torch.nn.CrossEntropyLoss(reduction='none')
WHISPER_PROMPT_TOKENS = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
WHISPER_MAX_DECODER_POSITIONS = 448
WHISPER_MAX_INPUT_SECONDS = 30.0

# Duration-based output-length cap for beam search: max_new_tokens = rate * duration + floor.
# Deterministic beam search on whisper-tiny occasionally falls into repetition loops ("ha ha ha ...")
# that run to the 444-token limit. Capping by what can physically be spoken in the segment bounds these.
# Calibrated on all 87,421 train GT segments (whisper tokenizer, incl. EOS): median 3.6 tok/s,
# p99.9 10.4 tok/s, segments < 1 s have <= 14 tokens; 10 * dur + 10 covers 100% of them.
MAX_TOKENS_PER_SECOND = 10
MIN_TOKEN_BUDGET = 10


def get_llm_log_probs(texts: list[str]) -> list[float]:
    """
    Computes the average log probability of a sequence of text 
    under the causal LLM for a batch of texts.
    """

    # Tokenize the generated texts for the LLM
    llm_inputs = llm_tokenizer(texts, return_tensors="pt", padding=True).to(DEVICE)
    
    with torch.no_grad():
        llm_outputs = llm_model(**llm_inputs)
        logits = llm_outputs.logits     # (batch_size, seq_len, vocab_size)
        
    # Causal LM predicts the next token. Shift logits and labels to align them.
    shift_logits = logits[..., :-1, :].contiguous()             # (batch_size, seq_len, vocab_size)
    shift_labels = llm_inputs.input_ids[..., 1:].contiguous()   # (batch_size, seq_len)
        
    # CrossEntropyLoss computes -log(prob)
    # maximizing log prob is minimizing cross entropy loss
    loss = LOSS_FN(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))     # (batch_size * seq_len, )
    loss = loss.view(shift_labels.size(0), shift_labels.size(1))                            # (batch_size, seq_len)
    
    # Mask out padding tokens
    attention_mask = llm_inputs.attention_mask[..., 1:].contiguous()                        # (batch_size, seq_len)
    
    # Average loss per sequence (only over valid tokens)
    sum_loss = (loss * attention_mask).sum(dim=1)
    valid_tokens = attention_mask.sum(dim=1).clamp(min=1)
    llm_scores = -(sum_loss / valid_tokens)


    return llm_scores.tolist()



def beam_search_transcription(model, processor, input_features, num_beams, duration_s):
    """
    True beam search returning the top-`num_beams` distinct hypotheses of a single search.

    Whisper's own generate() cannot do this: when num_return_sequences > 1 it repeat_interleaves the
    input and runs num_return_sequences independent searches keeping only the best of each
    (transformers/models/whisper/generation_whisper.py), so without sampling all "beams" are identical.
    We therefore call the generic GenerationMixin.generate directly with Whisper's prompt as
    decoder_input_ids. Segments are < 30 s (short-form), so no long-form / timestamp logic is lost;
    suppress_tokens / begin_suppress_tokens from the generation config are still applied.
    """
    prompt_ids = processor.tokenizer.convert_tokens_to_ids(WHISPER_PROMPT_TOKENS)
    decoder_input_ids = torch.tensor([prompt_ids], device=input_features.device)

    # Output budget scales with audio duration (the feature extractor truncates input at 30 s)
    max_new_tokens = min(
        int(MAX_TOKENS_PER_SECOND * min(duration_s, WHISPER_MAX_INPUT_SECONDS)) + MIN_TOKEN_BUDGET,
        WHISPER_MAX_DECODER_POSITIONS - len(prompt_ids),
    )

    with torch.no_grad():
        outputs = GenerationMixin.generate(
            model,
            input_features=input_features,
            decoder_input_ids=decoder_input_ids,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )

    decoded_results = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    decoded_results = [text.strip() for text in decoded_results]

    # Per-token log probs of each returned beam. Beam search's scores are log_softmax of the raw logits
    # (no temperature); processors only mask suppressed tokens, which are never selected.
    # beam_indices is required so each step's score is gathered from the correct beam.
    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, outputs.beam_indices, normalize_logits=False
    )   # (num_beams, max_beam_length)

    # Positions after a beam finished are filled with 0 -> average only over the beam's real tokens (incl. EOS)
    valid_mask = (outputs.beam_indices[:, :transition_scores.shape[1]] >= 0).to(transition_scores.dtype)
    asr_scores = (
        (transition_scores * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
    ).float().tolist()

    return decoded_results, asr_scores


def sample_transcription(model, processor, input_features, num_beams):
    """
    [LEGACY] Stochastic sampling — Whisper's generate() treats temperature > 0 as do_sample=True and
    runs num_beams independent sampled decodes (see beam_search_transcription docstring), so the
    "beams" are i.i.d. samples, not beam search hypotheses. Kept for reproducing beam_results*.json.
    """
    with torch.no_grad():
        outputs = model.generate(
            input_features=input_features,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            temperature = 0.5,
            return_dict_in_generate=True,
            output_scores=True
        )

    decoded_results = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    decoded_results = [text.strip() for text in decoded_results]

    # Transition-score based ASR log probs — these are probabilities under the *processed*
    # logits (temperature applied), not the true model distribution.
    transition_scores = model.compute_transition_scores(
        outputs.sequences, outputs.scores, normalize_logits=True
    )

    # Handle potential -inf values gracefully to prevent NaN when calculating mean
    transition_scores = torch.where(
        torch.isinf(transition_scores),
        torch.tensor(-100.0, device=transition_scores.device),
        transition_scores
    )
    asr_scores = transition_scores.mean(dim=1).tolist()

    return decoded_results, asr_scores


def perform_transcription(
        model,
        processor,
        audio_chunk,
        num_beams,
        decoding = "sample",
        print_beam_results = False
):
    # Preprocess the audio into spectrogram features
    inputs = processor(
        audio_chunk, 
        sampling_rate=SAMPLING_RATE, 
        return_tensors="pt"
    ).to(DEVICE)

    # Cast features to match model precision if using bfloat16/half
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(model.dtype)

    # Generate text + per-beam ASR avg log probs
    if decoding == "beam":
        decoded_results, asr_scores = beam_search_transcription(
            model, processor, inputs["input_features"], num_beams,
            duration_s=len(audio_chunk) / SAMPLING_RATE,
        )
    else:
        decoded_results, asr_scores = sample_transcription(model, processor, inputs["input_features"], num_beams)

    # Compute LLM Log Probs
    llm_scores = get_llm_log_probs(decoded_results)
    
    # Format the results
    beam_results = {}
    for i, (text, asr_score, llm_score) in enumerate(zip(decoded_results, asr_scores, llm_scores)):
        beam_results[f'beam_{i+1}'] = {'text': text, 'asr_avg_log_prob': asr_score, 'llm_avg_log_prob': llm_score}

        if print_beam_results:
            LOGGER.info(f"Beam {i + 1}: '{text}' (ASR avg log prob: {asr_score:.4f}, LLM avg log prob: {llm_score:.4f})")

    return beam_results


def get_ground_truth_segments(gt_transcript_path: Path):
    # Fetch all lines
    with open(gt_transcript_path, "r") as f:
        gt_lines = f.read().strip().split("\n")

    for i, line in enumerate(gt_lines):
        start, end = extract_timestamps(line)
        # Split on the "]:" after the speaker tag — a plain ":" split truncates GT text containing colons
        text = line.split("]:", 1)[1].strip()
        speaker_match = re.search(r"\[Speaker ([^\]]+)\]", line)
        gt_lines[i] = {
            "start": start,
            "end": end,
            "text": text,
            "speaker": speaker_match.group(1) if speaker_match else None,
        }

    return gt_lines






def add_partial_noise(
    chunk: np.ndarray,
    noise_fraction: float,
    scale: float = 0.002,
) -> np.ndarray:
    
    n = len(chunk)
    noise_len = int(n * noise_fraction)
    max_start = n - noise_len
    start = np.random.randint(0, max_start + 1) if max_start > 0 else 0

    noised = chunk.copy()
    noised[start : start + noise_len] += np.random.normal(loc=0.0, scale=scale, size=noise_len).astype(chunk.dtype)
    return noised


# Driver Code
def run(args_list=None):

    # ┌───────────────────────────────────────────────┐
    # │                 HOUSEKEEPING                  │
    # └───────────────────────────────────────────────┘
    exp_name = os.path.basename(__file__)
    
    # Perform CLI Argument Parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-model-name", type=str, default="openai/whisper-tiny")
    parser.add_argument("--dataset-path", type=str, default="./shared/datasets/amicorpus/train")
    parser.add_argument("--llm-model-name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--meeting-name", type=str, default="")
    parser.add_argument(
        "--decoding", type=str, choices=["sample", "beam"], default="sample",
        help="'sample' = legacy temperature-0.5 sampling (writes beam_results*.json); "
             "'beam' = true deterministic beam search (writes beam_search_results*.json)."
    )
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument("--add-noise", action="store_true", help="Add Gaussian noise to the entire waveform before chunking.")
    noise_group.add_argument("--add-partial-noise", action="store_true", help="Add Gaussian noise to a random sub-segment of each audio chunk.")
    noise_group.add_argument("--add-word-noise", action="store_true", help="Corrupt randomly chosen content word(s) of each GT segment with noise at --snr-db relative to the word's loudness.")
    parser.add_argument("--noise-fraction", type=float, default=0.30, help="Fraction of each chunk to noise in --add-partial-noise mode.")
    parser.add_argument("--noise-seed", type=int, default=47, help="Random seed for partial noise sub-segment selection. Default: 47")

    # Word-level noise options (only used with --add-word-noise)
    parser.add_argument("--snr-db", type=float, default=-5.0, help="Word noise SNR in dB relative to the word's RMS (lower = stronger). Default: -5")
    parser.add_argument("--word-noise-mode", type=str, choices=["add", "replace"], default="add", help="'add' noise on top of the word, or 'replace' the word's audio with noise.")
    parser.add_argument("--words-per-segment", type=int, default=1, help="Number of content words to corrupt per segment. Default: 1")
    parser.add_argument("--min-word-dur", type=float, default=0.1, help="Minimum word duration (s) to be eligible for noising. Default: 0.1")
    parser.add_argument("--noise-pad", type=float, default=0.05, help="Padding (s) on each side of the word's noise span. Default: 0.05")
    parser.add_argument("--ami-words-path", type=str, default="./shared/datasets/amicorpus/ami_public_manual_1.6.2/words", help="Directory with AMI <MEETING>.<SPK>.words.xml files.")

    args, _ = parser.parse_known_args(args_list)

    # Parse CLI arguments to global variables
    ASR_MODEL_NAME = args.asr_model_name
    LLM_MODEL_NAME = args.llm_model_name
    DATASET_PATH = Path(args.dataset_path)
    NUM_BEAMS = args.num_beams
    ADD_NOISE = args.add_noise
    ADD_PARTIAL_NOISE = args.add_partial_noise
    NOISE_FRACTION = args.noise_fraction
    NOISE_SEED = args.noise_seed
    DECODING = args.decoding
    ADD_WORD_NOISE = args.add_word_noise
    AMI_WORDS_PATH = Path(args.ami_words_path)

    # Output file naming: noise condition suffix + decoding-specific prefixes,
    # so beam-search runs never overwrite the legacy sampled outputs
    if ADD_NOISE:
        noise_suffix = "_noise"
    elif ADD_PARTIAL_NOISE:
        noise_suffix = "_partial_noise"
    elif ADD_WORD_NOISE:
        # Mode + SNR in the name so different word-noise settings don't overwrite each other
        noise_suffix = f"_word_noise_{args.word_noise_mode}_snr{args.snr_db:g}"
    else:
        noise_suffix = ""

    if DECODING == "beam":
        transcript_filename = f"asr_transcript{noise_suffix}.txt"
        beam_results_filename = f"beam_search_results{noise_suffix}.json"
    else:
        transcript_filename = f"custom_transcript_gt_segments{noise_suffix}.txt"
        beam_results_filename = f"beam_results{noise_suffix}.json"

    # Set global numpy seed for reproducible partial-noise sub-segment selection
    np.random.seed(NOISE_SEED)

    # Other Global Variables
    global DEVICE
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # Build the LOGGER here
    # first arg is
    global LOGGER
    LOGGER = get_logger(exp_name)    
    LOGGER.info(
        f"{"="*100}\n\t\t\t\tRunning script: {exp_name}\n{"="*100}"
    )

    # Log received args
    received_args_log = "".join([f"|---> {arg}: {value}\n" for arg, value in vars(args).items()])
    LOGGER.info(
        f"Received the following arguments:\n{received_args_log}"
    )
    
    # Log important variables
    LOGGER.info(f"Target device for model: {DEVICE}")

    # ┌───────────────────────────────────────────────┐
    # │                  LOAD DATA                    │
    # └───────────────────────────────────────────────┘
    if args.meeting_name:
        meeting_folders=[DATASET_PATH / args.meeting_name]
    else:
        # Fetch all dataset meeting folders
        meeting_folders = [f for f in DATASET_PATH.iterdir() if f.is_dir() ]
    

    # ┌───────────────────────────────────────────────┐
    # │                 LOAD MODELS                   │
    # └───────────────────────────────────────────────┘
    LOGGER.info(f"Loading HF Model: {ASR_MODEL_NAME}...")

    # AutoProcessor handles text tokenization AND audio feature extraction
    processor = AutoProcessor.from_pretrained(ASR_MODEL_NAME)

    # AutoModelForSpeechSeq2Seq handles the actual encoder-decoder network
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        ASR_MODEL_NAME,
        device_map=DEVICE,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )

    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"

    # Load Voice Activity Detection (VAD) Model
    LOGGER.info("Loading Silero VAD Model...")
    vad_model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False
    )
    (get_speech_timestamps, _, _, _, _) = utils
    vad_model = vad_model.to(DEVICE)

    # Load ECAPA-TDNN Model for Speaker Enrollment and Diarization
    LOGGER.info("Loading SpeechBrain ECAPA-TDNN Model...")
    speaker_classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": DEVICE}
    )

    # Load LLM (Model + Tokenizer) for LLM Log Prob calculation
    global llm_tokenizer
    llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token
    
    global llm_model
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        dtype=torch.bfloat16,
        device_map=DEVICE
    )
    llm_model.eval()

    # Wrap logging with tqdm
    with logging_redirect_tqdm(loggers=[LOGGER]):

        # Prcoess all Meeting Folders
        for meeting_folder in tqdm(meeting_folders, position=0, leave=True, desc="Meetings"):
            LOGGER.info(f"Processing meeting: {meeting_folder.name}")

            # [OPTIONAL] Skip if beam results already exist for this meeting
            # if (meeting_folder / "artifacts" / "beam_results.json").exists():
            #     LOGGER.info("Skipping as beam results already exists!")
            #     continue

            # Prep audio and transcript folders
            audio_folder = meeting_folder / "audio"
            transcripts_folder = meeting_folder / "transcripts"

            # Load Ground Truth Segments
            gt_segments = get_ground_truth_segments(transcripts_folder / "parsed_diarized_gt.txt")

            # Load AMI word-level timestamps (only needed for word noise)
            if ADD_WORD_NOISE:
                words_by_speaker = load_meeting_words(AMI_WORDS_PATH, meeting_folder.name)
                if not words_by_speaker:
                    raise FileNotFoundError(f"No AMI word files for {meeting_folder.name} in {AMI_WORDS_PATH}")

            # Fetch all wav files
            all_wavs = list(audio_folder.rglob("*.wav"))

            # Separate the Mix from the individual Headsets
            mix_file_path = next(f for f in all_wavs if "Mix-Headset" in f.name)
            headset_files = [f for f in all_wavs if "Mix-Headset" not in f.name and "Headset" in f.name]

            # ┌───────────────────────────────────────────────┐
            # │               SPEAKER ENROLLMENT              │
            # └───────────────────────────────────────────────┘
            LOGGER.info(f"Extracting enrollment embeddings for {len(headset_files)} speakers...")
            enrolled_profiles = {}

            # Construct a map of headset to speaker name
            headset_to_speaker_map = get_headset_to_speaker_map(headset_files)
            
            for headset_file in headset_files:
                # Use the filename (e.g., "ES2005a.Headset-0") as the speaker label
                speaker_id = headset_to_speaker_map[headset_file.stem.split('.')[-1]]
                
                speaker_embedding = extract_enrollment_embedding(
                    headset_file, 
                    speaker_classifier, 
                    vad_model,
                    get_speech_timestamps,
                    DEVICE
                )

                if speaker_embedding is not None:
                    enrolled_profiles[speaker_id] = speaker_embedding

            # ┌───────────────────────────────────────────────┐
            # │          TRANSCRIPTION AND DIARIZATION        │
            # └───────────────────────────────────────────────┘
            LOGGER.info(f"Transcribing audio: {mix_file_path.name}")
            waveform, _ = sf.read(mix_file_path) # waveform shape: (num_frames,)

            # If stereo (shape [frames, channels]), convert to mono by averaging channels
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)

            # Add Gaussion Noise (Optional)
            if ADD_NOISE:
                waveform = waveform + np.random.normal(loc=0.0, scale=0.002, size=waveform.shape)

            waveform = waveform.astype("float32")

            # Diarization variables
            speaker_separated_data = []
            last_valid_speaker = "UNKNOWN" # Keep track of the last successfully identified speaker
            
            for seg_idx, segment in enumerate(tqdm(gt_segments, desc="Transcribing", position=1, leave=False, mininterval=1.0)):

                # Extract Start and End Frame.
                # int() is required here: numpy array indices must be integers.
                # Multiplying a float timestamp by SAMPLING_RATE yields a float
                # frame number (e.g., 15.87 * 16000 = 253920.0); int() truncates
                # it to a valid index. This does NOT lose audio — the sub-sample
                # remainder (<1 frame, <0.0001 s) is negligible.
                start_frame = int(segment["start"] * SAMPLING_RATE)
                end_frame = int(segment["end"] * SAMPLING_RATE)

                # Extract gt text
                gt_text = segment["text"]

                # Retrieve audio chunk
                chunk = waveform[start_frame: end_frame]

                # Add partial Gaussian noise to a random sub-segment (optional)
                if ADD_PARTIAL_NOISE:
                    chunk = add_partial_noise(chunk, NOISE_FRACTION, scale=0.002)

                # Corrupt content word(s) of this segment (optional)
                noise_record = None
                if ADD_WORD_NOISE:
                    # Per-segment RNG: the same segment always gets the same target + noise,
                    # regardless of which / how many meetings are processed
                    rng = np.random.default_rng([NOISE_SEED, seg_idx])
                    segment_words = get_segment_words(
                        words_by_speaker, segment["speaker"], segment["start"], segment["end"]
                    )
                    targets = select_target_words(
                        segment_words, segment["start"], rng,
                        k=args.words_per_segment, min_word_dur=args.min_word_dur,
                    )
                    if targets:
                        chunk, applied = add_word_noise(
                            chunk, segment["start"], targets,
                            snr_db=args.snr_db, mode=args.word_noise_mode, pad_s=args.noise_pad,
                            sampling_rate=SAMPLING_RATE, rng=rng,
                        )
                        if applied:
                            noise_record = {
                                "mode": args.word_noise_mode,
                                "snr_db": args.snr_db,
                                "seed": NOISE_SEED,
                                "targets": applied,
                            }

                # TRANSCRIPTION
                beam_results = perform_transcription(
                    model = model,
                    processor = processor,
                    audio_chunk = chunk,
                    # print_beam_results=True,
                    num_beams=NUM_BEAMS,
                    decoding=DECODING
                )

                # DIARIZATION
                chunk_tensor = torch.from_numpy(chunk).unsqueeze(0).to(DEVICE) # (1, num_frames)

                # If the chunk contains audio less than 1 second
                # Assign last speaker as the speaker
                if chunk_tensor.shape[1] < SAMPLING_RATE:
                    best_speaker = last_valid_speaker
                
                else:
                    with torch.no_grad():
                        chunk_emb = speaker_classifier.encode_batch(chunk_tensor).squeeze()
                    
                    best_speaker = "UNKNOWN"
                    highest_sim = -1.0
                    
                    # Compare this phrase against all enrolled profiles using Cosine Similarity
                    for speaker_name, profile_emb in enrolled_profiles.items():
                        sim = F.cosine_similarity(chunk_emb, profile_emb, dim=0).item()
                        if sim > highest_sim:
                            highest_sim = sim
                            best_speaker = speaker_name

                    if best_speaker != "UNKNOWN":
                        last_valid_speaker = best_speaker
                
                # Store float timestamps directly — int() would re-truncate the sub-second precision
                speaker_separated_data.append({
                    "speaker": best_speaker,
                    "beam_results": beam_results,
                    "start": segment["start"],
                    "end": segment["end"],
                    "gt_text": gt_text,
                    "noise": noise_record
                })

            # ┌───────────────────────────────────────────────┐
            # │                FORMAT & SAVE                  │
            # └───────────────────────────────────────────────┘
            # Format and save a transcript using beam 1's results
            diarized_lines = []
            for data in speaker_separated_data:
                beam_1_text = data["beam_results"]['beam_1']["text"]
                diarized_lines.append(f"({data['start']} - {data['end']})[{data['speaker']}]: {beam_1_text.strip()}\n")

            transcript_file_path = transcripts_folder / transcript_filename
            with open(transcript_file_path, "w", encoding="utf-8") as f:
                f.write("".join(diarized_lines))
                
            LOGGER.info(f"Saved transcript for {transcript_file_path}\n\n")      


            # Format and save a JSON using all beams results
            json_results = []
            for data in speaker_separated_data:
                # Start with Ground Truth Text
                result = {
                    "gt": data["gt_text"]
                }

                # Add all Beam results
                result.update(data["beam_results"])

                # Word-noise metadata (null when no eligible word); other modes keep the old schema
                if ADD_WORD_NOISE:
                    result["noise"] = data["noise"]

                # Accumulate in a list
                json_results.append(result)

            artifacts_folder = meeting_folder / "artifacts"
            os.makedirs(artifacts_folder, exist_ok = True)

            beam_results_path = artifacts_folder / beam_results_filename
            with open(beam_results_path, "w") as f:
                json.dump(json_results, f, indent=4)

            LOGGER.info(f"Saved beam results for {beam_results_path}\n\n")  


# FOR FIXING WORDS GETTING CUT OFF AT THE END OF TRANSCRIPTION
# TODO: Keep Float Timestamps from the GT to fix the truncation of ending bits of each transcription line
# TODO: Add Guards against empty chunks (GT lines with (51 - 51): Mm-hmm)
# TODO: Add Modest Padding (0.2-0.3 seconds on each side)
# TODO [LOW PRIORITY]: Handle GT segments longer than 30 s. WhisperFeatureExtractor defaults to
#       truncation=True, so audio past 30 s is silently dropped (train: 441 segs / 0.5%, max 124 s;
#       validation: 124 segs / 1.2%, max 290 s; ~3-4% of words sit in such segments). Root cause is the
#       GT parser (parser/word_level_diarized.py) splitting only on sentence-ending punctuation —
#       PAUSE_THRESHOLD is defined but unused. Fixing segmentation changes row alignment of every
#       artifact; alternative is sub-chunking >30 s segments here and concatenating the transcripts.

# EXTRA CHANGES
# TODO: Try with dropping do_sample

