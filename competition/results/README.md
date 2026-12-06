# Results

Every run directory holds what `mtx.evaluate.run` writes: `generations.jsonl` (each clip's answer and scores),
`report.json` and `report.txt` (means overall, per kind and per source), `run.json` (system, eval set, budget) and
the vLLM server logs. Each comparison directory holds `comparison.json` and `comparison.txt` from
`mtx.evaluate.paired`, which recomputes them from the two `generations.jsonl` files it names. The eval sets are in the
dataset repo `bgkb/halo-competition-submission-music-transcription-data`.

| Path | What |
|---|---|
| `fresh/` | The reported result: the fresh test set (`eval/fresh.jsonl`), base model and round 2, three runs each (`@repeat-2`, `@repeat-3`), and Basic Pitch's notes (`basic-pitch/notes.jsonl`) scored as an outside transcriber |
| `fresh/round-02-vs-base`, `fresh/round-02-vs-basic-pitch`, `fresh/round-02-vs-cue-reader` | Clip-by-clip comparisons of the first runs |
| `fresh/cue-reader`, `fresh/cue-reader-min-level-2` | The cue reader, a rule with no learning that writes a note at every run of start cues in the prompt (`mtx.evaluate.run --heuristic --keep_overtones --merge_cue_runs`), and the same keeping only cues at level `b` or above (`--min_level 2`) |
| `fresh/bgkb__halo-competition-submission-music-transcription@samples8-t0.7`, `val/` the same | Round 2 sampled 8 times per clip at temperature 0.7 (`mtx.evaluate.run --samples 8 --temperature 0.7`); the report scores each clip's first sample |
| `fresh/greedy-plus-votes-3`, `fresh/greedy-plus-votes-3-vs-round-02` | `mtx.evaluate.vote --greedy --min_votes 3`: round 2's first greedy run plus every note at least 3 of the 8 samples agree on, and its clip-by-clip comparison with that greedy run |
| `val/vote-sweep`, `val/greedy-plus-votes-sweep`, `val/greedy-plus-votes-3`, `val/greedy-plus-votes-3-vs-round-02` | The choice of the threshold on the val split: every threshold from 1 to 8 for the samples alone and added to the greedy answers, then the chosen one |
| `fresh/errors-votes` | `mtx.evaluate.errors` on round 2's first run with and without the votes |
| `fresh/errors` | `mtx.evaluate.errors` on the cue reader, Basic Pitch and round 2's first run: false notes by kind, missed notes by what the prompt showed, start cues kept and dropped, recall on octave doublings and quick restrikes |
| `recordings/round-02` | Round 2 on every 5 s window of 40 whole MAESTRO recordings (`recordings/maestro-fresh-v1`) |
| `recordings/stitched-vs-basic-pitch` | `mtx.evaluate.pieces`: the windows stitched into whole pieces and scored per recording, against Basic Pitch run on the whole audio |
| `val/` | The round pick on the train build's val split: GRPO rounds 1 and 2, and a third round with the Dr. GRPO loss that was dropped |
| `general/` | GSM8K (500) and MMLU (1,000) answered by the base model and round 2, thinking off and on, and `comparison.txt`, the paired bootstrap of `mtx.evaluate.general compare` |
| `reproduce/` | Reports only: `run.command`, unchanged, on one H200 on Modal after the model and dataset were made public, with no Hugging Face token and an empty cache; `verify.json` says how it ran |
| `reproduce-timing/` | Reports only: an earlier timing of `run.command` on one H200 on Modal with an empty Hugging Face cache, before the repos were public; `timing.json` says how it differed from the command |
| `val/tree-reader`, `fresh/tree-reader` | The tree reader, a baseline with no LLM that reads the same prompt text (`baselines/tree_reader.py`): gradient-boosted trees (scikit-learn 1.9.1) keep or drop every start of a run of peaks or of start cues, and a second model sets each note's duration. It trains on 10,000 seeded clips of the train build's train split; its threshold, 0.35, was chosen on the val split (`val/tree-reader/sweep.txt`), and the fresh set was scored once at it |
| `val/tree-reader-cqt-peaks` | The same reader trained and scored on the CQT-peak text of the same clips (format cqtpk-v2), val only |
| `fresh/tree-reader-vs-round-02`, `fresh/tree-reader-vs-greedy-plus-votes-3`, `val/tree-reader-vs-round-02`, `val/tree-reader-vs-greedy-plus-votes-3`, `val/tree-reader-cqt-peaks-vs-tree-reader` | Clip-by-clip comparisons of the tree reader with round 2's first run, with round 2 plus the votes, and with itself on CQT peaks |
| `val/basic-pitch` | Basic Pitch's notes on the val split (`mtx.data.export_audio split --split val`, then `baselines/run_basic_pitch.py`), scored as an outside transcriber |
| `val/ridge-basic-pitch`, `val/ridge-mert-l6`, `val/ridge-mert-l12`, `val/ridge-whisper-l6`, `val/ridge-whisper-l12` | `baselines/ridge_reader.py`: a closed-form ridge from frozen frame features (each 40 ms frame with two neighbours on each side) to the 88-key frame and onset rolls, fitted on 3,500 seeded train clips, with the penalty and decoding thresholds chosen on 500 more (`ridge.json`). The features are Basic Pitch's posteriors (`baselines/basic_pitch_posteriors.py`) and layers 6 and 12 of MERT-v1-95M and Whisper-small (`baselines/encoder_frames.py`, pinned Hub commits) |
| `val/ridge-*-vs-basic-pitch`, `val/round-02-vs-ridge-basic-pitch`, `val/greedy-plus-votes-3-vs-ridge-basic-pitch` | Clip-by-clip comparisons on val |
| `fresh/ridge-basic-pitch` | The ridge on Basic Pitch's posteriors, with the fit and choices of `val/ridge-basic-pitch`, run once on the fresh set |
| `fresh/ridge-basic-pitch-vs-basic-pitch`, `fresh/round-02-vs-ridge-basic-pitch`, `fresh/greedy-plus-votes-3-vs-ridge-basic-pitch`, `fresh/greedy-plus-votes-3-vs-cue-reader` | Clip-by-clip comparisons on the fresh set |
| `development/eval-full/` | Reports only: the test split of the train build (1,800 clips) on which the rounds were compared during development, with the onset heuristic, the base, SFT, rounds 1 to 3 and the Dr. GRPO round 3 |
| `fresh/transkun`, `fresh/transkun-vs-round-02`, `fresh/transkun-vs-greedy-plus-votes-3` | Transkun 2.0.1's bundled piano model (MIT; its paper trains on MAESTRO v3.0.0's train split, and every MAESTRO-derived fresh clip comes from the test split), scored as an outside transcriber (`baselines/run_transkun.py` on the `mtx.data.export_audio` index, notes in `notes.jsonl`), and its clip-by-clip comparisons with round 2's first run and with greedy plus votes |
| `development/eval-mini/sft-probe-cqt-peaks`, `development/eval-mini/sft-probe-basic-pitch`, `development/eval-mini/sft-probe-basic-pitch-vs-cqt-peaks` | The same 150-step LoRA SFT probe (the `probe` tier) trained on CQT-peak text (format cqtpk-v2) and on Basic Pitch text (bpnote-v1, the same clips and targets), scored on the train build's 200-clip eval-mini, and their paired comparison |
| `development/eval-mini/sft` | The full SFT (all 37,163 clips, Basic Pitch text) on the same 200 clips |
| `development/eval-mini/input-cqt-peaks-vs-basic-pitch`, `val/input-cqt-peaks-vs-basic-pitch` | `mtx.evaluate.inputs` on both builds: prompt tokens, and the share of reference notes whose pitch the text holds within a frame of their onset, with and without a start mark, over notes and as a mean over clips |

To score Basic Pitch again: `mtx.data.export_audio clips --build_dir <clips/fresh-v1-bpnote> --eval_set eval-full`
on the dataset repo's fresh clip table, which holds the audio, then `baselines/run_basic_pitch.py` on the index it
writes, then `mtx.evaluate.run --external <notes> --eval_set <eval/fresh.jsonl>`.

To run the ridge again: `mtx.data.export_audio split --build_dir <clips/train-v1-bpnote> --split train --sample 4000
--seed 0` and `--split val` (and `clips --eval_set eval-full` on the fresh build); then
`baselines/basic_pitch_posteriors.py` or `baselines/encoder_frames.py <mert|whisper>` on each index; then
`baselines/ridge_reader.py --train <train frames> --train_build <clips/train-v1-bpnote> --apply <eval frames> <out dir>`
and `mtx.evaluate.run --external <out dir>/notes.jsonl`. The tree reader: `baselines/tree_reader.py --build_dir
<clips/train-v1-bpnote> --output_dir <dir> --test_set <eval/fresh.jsonl>`. The CQT-peak build (`train-v1`) is not
published; `mtx.data` rebuilds it from the same sources.
