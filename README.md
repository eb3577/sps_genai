
# GPT-2 question answering

The Module 9 stage fine-tunes [GPT-2](https://huggingface.co/openai-community/gpt2)
on [SQuAD](https://huggingface.co/datasets/rajpurkar/squad). It computes
causal language-model loss on answer tokens and the end-of-sequence token.
SQuAD's validation split serves as the held-out test set.

The Module 11 stage starts from the SQuAD checkpoint and samples answers
with the current policy. Each sampled token is an action, and an episode
ends at EOS or the generation limit. The notebook’s REINFORCE update
weights every sampled token’s log-probability by the terminal reward minus
a running baseline. The reward favors a single line of one to three words
and gives credit for word overlap with the reference answer. Training
prints format compliance and average answer token F1 on the same
held-out questions before and after the policy updates.

Run both stages from the project root:

```sh
uv run python train_llm.py
```

Use `--stage sft` to train the SQuAD model independently and `--stage rl` to
post-train an existing SQuAD checkpoint. Checkpoints are written to
`checkpoints/llm/sft` and `checkpoints/llm/rl`. For a short pipeline check:

```sh
uv run python train_llm.py --sft-examples 8 --rl-examples 4 --eval-examples 2 --rl-epochs 1
```

Start the API:

```sh
uv run fastapi dev app/main.py
```

```sh
curl -X POST http://127.0.0.1:8000/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"Who wrote Frankenstein?","context":"Mary Shelley wrote Frankenstein.","length":32}'
```

Pass the question in `start_word` and the source passage in the optional
`context` field. `length` limits the number of newly generated tokens.
The endpoint returns `{"generated_text": "..."}` and serves the RL checkpoint
when available, falling back to the SQuAD checkpoint. Restart the server
after training to load the new checkpoint.
