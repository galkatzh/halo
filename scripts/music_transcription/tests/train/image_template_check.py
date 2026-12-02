"""Run in the Halo image by test_train_images: the thinking-off contract between training and serving.

SFT's render of [user, assistant] must be the serving prompt (generation prompt, thinking off) plus the answer and the
end of turn, and offline GRPO's prompt/completion split must put the scored answer after that same serving prompt.
  python3 image_template_check.py <tokenizer dir>     (prints ok, raises otherwise)
"""

from __future__ import annotations

import random
import sys

from mtx import fmt
from train_fixtures import build_clip
from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template, render_conversation
from halo.data.pipeline.prompt_completion import render_prompt_completions

# The generation prompt's tail with thinking off, as the serving side renders it.
THINK_OFF_HEADER = "<|im_start|>assistant\n<think></think>"
END_OF_TURN = "<|im_end|>\n"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
    clip = build_clip(random.Random(0), "c", piece_id="p", split="train", source="s", kind="real")
    frames_text = fmt.encode_frames(fmt.frames_from_prompt(clip["prompt"]))
    prompt = fmt.build_messages(frames_text, clip["n_frames"])
    answer = clip["target"]
    served = render_chat_template(tokenizer, prompt, add_generation_prompt=True, enable_thinking=False)
    assert served.endswith(THINK_OFF_HEADER), served[-80:]

    sft = render_conversation(
        tokenizer, prompt + [{"role": "assistant", "content": answer}], {}, conversation_field="m"
    )
    assert sft == served + answer + END_OF_TURN, (sft[-120:], served[-80:])
    ids_served = tokenizer(served, add_special_tokens=False)["input_ids"]
    ids_sft = tokenizer(sft, add_special_tokens=False)["input_ids"]
    assert ids_sft[: len(ids_served)] == ids_served, "the served prompt is not a token prefix of the SFT row"

    completion = [{"role": "assistant", "content": answer}]
    prompt_text, (completion_text,) = render_prompt_completions(
        lambda messages: render_chat_template(tokenizer, messages), prompt, [("completions", completion)]
    )
    assert prompt_text + THINK_OFF_HEADER == served, (prompt_text[-80:], served[-80:])
    assert completion_text == THINK_OFF_HEADER + answer + END_OF_TURN, completion_text[:80]
    print("ok")


if __name__ == "__main__":
    main()
