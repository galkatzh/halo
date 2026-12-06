# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): none, this is a post-training track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @galkatzh
- Branch of the public fork that holds the final code: work

## What changed and why

Nemotron 3.5 Lightning learns to transcribe music. It has no audio input, so each 5 s clip reaches it as text: per
40 ms frame, the pitches Basic Pitch's note model hears, with a confidence letter and onset cues. The model answers with one
note per line: onset frame, pitch, offset frame. It is trained with Halo: LoRA SFT on 37,163 clips of MAESTRO,
GuitarSet, Slakh, Lakh MIDI renders and procedural pieces, then two rounds of offline GRPO rewarded by the mir_eval
transcription metrics. The code is `scripts/music_transcription`, which builds the data, converts it, launches runs on HF Jobs,
Modal or Docker and scores them, and two recipes under `examples/`.

## Result

Note F1 on a fresh test set built after training, 1,223 clips from performances and pieces no training build holds:
**0.1056 for the base model, 0.6981 after training**. Mean of 3 runs per model, greedy, thinking off, at most 2,048
answer tokens, vLLM 0.32.0, one H200; training seed 42.

| Fresh test set, mean of 3 runs | Base | Round 2 |
|---|---|---|
| Reward (0.6 note F1 + 0.2 note-with-offset F1 + 0.2 frame F1) | 0.1035 | 0.5868 |
| Note precision / recall | 0.0799 / 0.2106 | 0.7995 / 0.6459 |
| Note-with-offset F1 | 0.0105 | 0.2912 |
| Frame F1 | 0.2033 | 0.5506 |
| Answers cut at 2,048 tokens; answer lines that do not parse (lower is better) | 0.266; 0.0534 | 0.0052; 0.0234 |
| Note F1: MAESTRO 502 / Lakh renders 479 / MAESTRO MIDI renders 232 / GuitarSet 10 clips | 0.1004 / 0.1005 / 0.1263 / 0.1266 | 0.7709 / 0.5541 / 0.8317 / 0.8351 |

| Against systems with no LLM | Other system | Round 2 |
|---|---|---|
| Fresh set, Basic Pitch's own notes: note F1 / note-with-offset F1 / frame F1 | 0.611 / 0.1749 / 0.5764 | 0.6981 / 0.2912 / 0.5506 |
| Fresh set, the cue reader, a rule that writes a note at every run of start cues in the prompt: same metrics | 0.659 / 0.1665 / 0.5559 | 0.6981 / 0.2912 / 0.5506 |
| 40 whole MAESTRO recordings (4.53 h), stitched from 5 s windows: note F1 / note-with-offset F1 / frame F1 | 0.6964 / 0.1313 / 0.5328 | 0.7548 / 0.3084 / 0.5113 |

| General check, one run each | Base | Round 2 |
|---|---|---|
| GSM8K (500), thinking off / on | 0.958 / 0.94 | 0.936 / 0.936 |
| MMLU (1000), thinking off / on | 0.803 / 0.854 | 0.803 / 0.854 |

The cue reader beats Basic Pitch's own decoder, so the gap to it is what the LLM learned: +0.0389 note F1 (95%
interval +0.0318 to +0.0460) and +0.1243 note-with-offset F1, paired over the fresh set, 0.0291 note F1 with each
clip's first 3 frames left out. `competition/results/fresh/errors` sorts every false and missed note by kind. Every
run, with its answers and logs, is in `competition/results`.

Sampling helps at a cost. Round 2 also writes 8 answers per clip at temperature 0.7, and every note at least 3 of them
agree on, where its greedy answer has none, is added to that answer (`mtx.evaluate.vote`). With the threshold chosen
on the val split, this adds +0.0228 note F1 on the fresh set (95% interval +0.0202 to +0.0257), recall rising by
0.0528 and precision falling by 0.0235, paired against round 2's first greedy run
(`competition/results/fresh/greedy-plus-votes-3`). It takes 9 answers per clip instead of 1.

## Why a pitch model reads the audio

Lightning has no audio input and Halo refuses audio rows, so the audio must become text, an image or vectors. As text,
a spectrogram loses. The same 150-step SFT scores 0.4149 note F1 on spectrogram-peak text and 0.6673 on Basic Pitch's,
on the same 200 development clips (+0.2524, 95% interval +0.2206 to +0.2833). A tree classifier trained on each text
scores 0.5796 and 0.7639 on the val split. As an image, it needs Super VL: its measured image fine-tune reserves 184 to
188 GB per GPU on B300, and Halo's offline GRPO takes text only. As vectors, a ridge from frozen MERT-v1-95M or
Whisper-small frames to the piano roll scores at best 0.5331 on val. Basic Pitch's notes score 0.6248 there, and the
same ridge on Basic Pitch's posteriors 0.7307.

Simpler learners read Basic Pitch's output better on note F1, paired over the fresh set. A tree classifier on the same
prompt text scores 0.7451: +0.0472 over round 2, +0.0243 over round 2 with votes. A ridge on Basic Pitch's full
posteriors scores 0.7148: +0.0169 over round 2, -0.0060 against it with votes. Transkun 2.0.1, a piano transcriber,
scores 0.7799 (+0.0820, +0.0591), and 0.9437 on the MAESTRO recordings. Code: `scripts/music_transcription/baselines`.

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host --entrypoint bash -v "$PWD:/workspace:ro" -w /workspace -v /tmp/mtx-eval:/tmp/mtx-eval -v "$HOME/.cache/huggingface:/root/.cache/huggingface" public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 scripts/music_transcription/launch/eval_models.sh hf://datasets/bgkb/halo-competition-submission-music-transcription-data/eval/fresh.jsonl /tmp/mtx-eval/run-$(date +%s) nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 bgkb/halo-competition-submission-music-transcription
```

It scores the base model, then the trained one, then compares them clip by clip. It needs 1 GPU. Run unchanged on one
H200 with no Hugging Face token and an empty cache, it took 13.9 min, both models' downloads included, and scored
0.1056 and 0.6988 note F1 (`competition/results/reproduce`). Training, on Hugging Face Jobs with 2 H200 per stage, from
`scripts/music_transcription`:

```bash
python -m launch.hf_jobs --bucket <namespace>/<bucket> --run_name <run> --max_hours 3.5 tier rl --rounds 2 --temperature 1.0 0.7 --data_repo bgkb/halo-competition-submission-music-transcription-data
```

## What it builds on

- [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), the base model, OpenMDW 1.1
- [Basic Pitch](https://github.com/spotify/basic-pitch) 0.4.0, Apache-2.0: its note model makes the prompts' features, and its notes are the comparison system
- Comparisons only: Transkun 2.0.1 (MIT), [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) (CC BY-NC 4.0), [Whisper-small](https://huggingface.co/openai/whisper-small) (Apache-2.0), scikit-learn 1.9.1 (BSD-3), and the frozen-encoder ridge map of a [public thread](https://x.com/latakian_/status/2127635696760271007), tested as a bound
- Data: [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro), CC BY-NC-SA 4.0; [GuitarSet](https://guitarset.weebly.com/), CC BY 4.0; [BabySlakh](https://zenodo.org/records/4603870), the first 20 tracks of [Slakh2100](https://zenodo.org/records/4599666), with the splits of [slakh-utils](https://github.com/ethman/slakh-utils), CC BY 4.0; [Lakh MIDI](https://colinraffel.com/projects/lmd/), CC BY 4.0
- SoundFonts GeneralUser GS 2.0, MuseScore General, FluidR3 GM and Salamander Grand Piano; the Aachen Impulse Response database 1.4 and pyroomacoustics
- FluidSynth, pyfluidsynth, pedalboard, pretty_midi, mido, librosa, soxr, music21, onnxruntime, soundfile, pyarrow, mir_eval, vLLM 0.32.0
- GSM8K and MMLU for the general check

Licenses and versions are in `builds_on` of `submission.yaml`.

## Limits

Each answer covers 5 s; whole pieces are stitched window by window, measured on piano recordings only. The model reads
Basic Pitch's output, not the audio, so a note Basic Pitch does not hear stays missed, and frame F1 stays below Basic
Pitch's own. A tree classifier and a ridge read that output better on note F1, and Transkun does much better on piano. It finds fewer fast repeated notes than Basic Pitch (4,699 against 5,316 of the 12,860 notes restruck within
80 ms). It writes pitch, onset and offset only. Real recordings are piano and guitar; other instruments are
rendered from MIDI, and Lakh renders stay the hardest source. The votes cost nine answers per clip. GSM8K with thinking off drops by 0.022; MMLU does not
move. MAESTRO's license makes the dataset non-commercial. Training was not rerun end to end from the published dataset.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @galkatzh, 2026-12-02
