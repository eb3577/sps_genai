"""Shared GPT-2 prompt formatting and local checkpoint inference."""

from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "openai-community/gpt2"
CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "llm"
SFT_CHECKPOINT = CHECKPOINT / "sft"
RL_CHECKPOINT = CHECKPOINT / "rl"
MAX_SEQUENCE_LENGTH = 512
MAX_ANSWER_TOKENS = 64


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prompt_tokens(tokenizer, question, context, token_budget):
    prompt = f"Context: {context.strip()}\nQuestion: {question.strip()}\nAnswer:"
    return tokenizer.encode(prompt, add_special_tokens=False)[-token_budget:]


@lru_cache(maxsize=1)
def load_checkpoint():
    for checkpoint in (RL_CHECKPOINT, SFT_CHECKPOINT):
        if (checkpoint / "config.json").is_file():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint, local_files_only=True
            ).to(get_device()).eval()
            return tokenizer, model
    raise RuntimeError("No GPT-2 checkpoint found. Run uv run python train_llm.py.")


@torch.no_grad()
def generate_answer(model, tokenizer, prompt, length):
    inputs = torch.tensor([prompt], device=model.device)
    output = model.generate(
        inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=length,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()


def generate_with_llm(question, context, length):
    tokenizer, model = load_checkpoint()
    prompt = prompt_tokens(tokenizer, question, context, MAX_SEQUENCE_LENGTH - length)
    return generate_answer(model, tokenizer, prompt, length)
