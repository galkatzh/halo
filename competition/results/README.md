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
| `development/eval-full/` | Reports only: the test split of the train build (1,800 clips) on which the rounds were compared during development, with the onset heuristic, the base, SFT, rounds 1 to 3 and the Dr. GRPO round 3 |

To score Basic Pitch again: `mtx.data.export_audio clips --build_dir <clips/fresh-v1-bpnote> --eval_set eval-full`
on the dataset repo's fresh clip table, which holds the audio, then `baselines/run_basic_pitch.py` on the index it
writes, then `mtx.evaluate.run --external <notes> --eval_set <eval/fresh.jsonl>`.
