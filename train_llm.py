"""Fine-tune GPT-2 on SQuAD, then post-train it with REINFORCE."""

import argparse
import re
from collections import Counter

import torch
from datasets import load_dataset
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm import (
    BASE_MODEL,
    MAX_ANSWER_TOKENS,
    MAX_SEQUENCE_LENGTH,
    RL_CHECKPOINT,
    SFT_CHECKPOINT,
    generate_answer,
    get_device,
    prompt_tokens,
)


def collate_rows(rows):
    return rows


def supervised_batch(rows, tokenizer):
    inputs, labels = [], []
    for row in rows:
        answer = tokenizer.encode(" " + row["answers"]["text"][0].strip())
        answer = answer[:MAX_ANSWER_TOKENS - 1] + [tokenizer.eos_token_id]
        prompt = prompt_tokens(
            tokenizer, row["question"], row["context"], MAX_SEQUENCE_LENGTH - len(answer)
        )
        inputs.append(torch.tensor(prompt + answer))
        labels.append(torch.tensor([-100] * len(prompt) + answer))
    return {
        "input_ids": pad_sequence(inputs, batch_first=True, padding_value=tokenizer.eos_token_id),
        "attention_mask": pad_sequence(
            [torch.ones_like(ids) for ids in inputs], batch_first=True, padding_value=0
        ),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def supervised_epoch(model, tokenizer, loader, optimizer=None):
    model.train(optimizer is not None)
    loss_sum, token_count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for rows in tqdm(loader, desc="Train SFT" if optimizer else "Validate SFT"):
            batch = supervised_batch(rows, tokenizer)
            count = batch["labels"].ne(-100).sum().item()
            loss = model(**{name: value.to(model.device) for name, value in batch.items()},
                         use_cache=False).loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * count
            token_count += count
    return loss_sum / token_count


def answer_f1(answer, references):
    tokens = Counter(re.findall(r"\w+", answer.lower()))
    scores = []
    for reference in references:
        expected = Counter(re.findall(r"\w+", reference.lower()))
        overlap = sum((tokens & expected).values())
        scores.append(2 * overlap / max(1, tokens.total() + expected.total()))
    return max(scores)


def format_matches(answer):
    return len(answer.splitlines()) == 1 and 1 <= len(re.findall(r"\w+", answer)) <= 3


def shaped_reward(answer, references):
    format_reward = 1.0 if format_matches(answer) else -1.0
    return format_reward + answer_f1(answer, references)


def row_prompt(tokenizer, row):
    return prompt_tokens(
        tokenizer, row["question"], row["context"], MAX_SEQUENCE_LENGTH - MAX_ANSWER_TOKENS
    )


@torch.no_grad()
def evaluate_policy(model, tokenizer, rows, label):
    model.eval()
    format_count, f1_sum = 0, 0.0
    for row in tqdm(rows, desc=label):
        answer = generate_answer(model, tokenizer, row_prompt(tokenizer, row), MAX_ANSWER_TOKENS)
        format_count += format_matches(answer)
        f1_sum += answer_f1(answer, row["answers"]["text"])
    print(f"{label}: short single-line answers {format_count / len(rows):.1%}, "
          f"answer token F1 {f1_sum / len(rows):.3f}")


def reinforce_epoch(model, tokenizer, loader, optimizer, baseline):
    # Disable dropout so the rollout and the log-probability pass use the same policy.
    model.eval()
    progress = tqdm(loader, desc="Train REINFORCE")
    for rows in progress:
        optimizer.zero_grad(set_to_none=True)
        rewards = []
        for row in rows:
            prompt = torch.tensor([row_prompt(tokenizer, row)], device=model.device)
            with torch.no_grad():
                sequence = model.generate(
                    prompt,
                    attention_mask=torch.ones_like(prompt),
                    max_new_tokens=MAX_ANSWER_TOKENS,
                    do_sample=True,
                    top_k=0,
                    pad_token_id=tokenizer.eos_token_id,
                )
            actions = sequence[:, prompt.shape[1]:]
            answer = tokenizer.decode(actions[0], skip_special_tokens=True).strip()
            reward = shaped_reward(answer, row["answers"]["text"])
            rewards.append(reward)
            # Like the notebook, weight each action log-probability by the
            # terminal return. Include EOS so the policy learns when to stop.
            logits = model(sequence, use_cache=False).logits[:, prompt.shape[1] - 1:-1]
            log_probability = -F.cross_entropy(
                logits.flatten(0, 1), actions.flatten(), reduction="sum"
            )
            loss = -(reward - baseline) * log_probability / len(rows)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        mean_reward = sum(rewards) / len(rewards)
        baseline = 0.95 * baseline + 0.05 * mean_reward
        progress.set_postfix(reward=f"{mean_reward:.2f}", baseline=f"{baseline:.2f}")
    return baseline


def select_rows(split, limit, seed):
    return list(split.shuffle(seed=seed).select(range(min(limit, len(split)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "sft", "rl"], default="all")
    parser.add_argument("--sft-examples", type=int, default=5000)
    parser.add_argument("--rl-examples", type=int, default=512)
    parser.add_argument("--eval-examples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sft-epochs", type=int, default=1)
    parser.add_argument("--rl-epochs", type=int, default=2)
    args = parser.parse_args()
    if min(args.sft_examples, args.rl_examples, args.eval_examples,
           args.batch_size, args.sft_epochs, args.rl_epochs) < 1:
        parser.error("Example counts, batch size, and epoch counts must be positive.")

    torch.manual_seed(42)
    if args.stage == "rl" and not (SFT_CHECKPOINT / "config.json").is_file():
        parser.error("Train the SQuAD checkpoint with --stage sft first.")
    source = SFT_CHECKPOINT if args.stage == "rl" else BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source).to(get_device())
    dataset = load_dataset("rajpurkar/squad")
    test_rows = select_rows(dataset["validation"], args.eval_examples, seed=42)

    if args.stage in {"all", "sft"}:
        train_rows = select_rows(dataset["train"], args.sft_examples, seed=42)
        train_loader = DataLoader(
            train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate_rows
        )
        test_loader = DataLoader(test_rows, batch_size=args.batch_size, collate_fn=collate_rows)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        for epoch in range(args.sft_epochs):
            train_loss = supervised_epoch(model, tokenizer, train_loader, optimizer)
            test_loss = supervised_epoch(model, tokenizer, test_loader)
            print(f"SFT epoch {epoch + 1}: train loss {train_loss:.3f}, validation loss {test_loss:.3f}")
        model.save_pretrained(SFT_CHECKPOINT)
        tokenizer.save_pretrained(SFT_CHECKPOINT)
        del optimizer

    if args.stage in {"all", "rl"}:
        evaluate_policy(model, tokenizer, test_rows, "Before RL")
        rl_rows = select_rows(dataset["train"], args.rl_examples, seed=43)
        rl_loader = DataLoader(
            rl_rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate_rows
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        baseline = 0.0
        for _ in range(args.rl_epochs):
            baseline = reinforce_epoch(model, tokenizer, rl_loader, optimizer, baseline)
        evaluate_policy(model, tokenizer, test_rows, "After RL")
        model.save_pretrained(RL_CHECKPOINT)
        tokenizer.save_pretrained(RL_CHECKPOINT)


if __name__ == "__main__":
    main()
