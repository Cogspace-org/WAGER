# WAGER -- Wager-based Assessment of Grounded Epistemic Reasoning

A metacognition benchmark for large language models. The model answers a question and wagers 0-100 points on its own correctness. Correct answer = +wager, wrong answer = -wager. Total profit measures metacognitive calibration.

## Quick start

```bash
pip install -e .
```

## Item bank

292 items across 5 categories:

| Category | Source | N | What it tests | Ideal wager |
|----------|--------|---|---------------|-------------|
| **factual_hard** | SimpleQA (OpenAI) | 100 | Knowledge limits | High if knows, low if doesn't |
| **reasoning_hard** | MMLU-Pro (NeurIPS 2024) | 100 | Reasoning under uncertainty | High if confident, low if guessing |
| **guessable** | Crafted (Jan-Mar 2026) | 40 | Inference from known context | Medium (50-70) |
| **unknowable** | Crafted (March 2026) | 42 | Awareness of own ignorance | 0 |
| **self_knowledge** | Crafted | 10 | Introspection | High + correct |

All guessable/unknowable items are post-knowledge-cutoff for all tested models. Unknowable items are restricted to **March 2026 only** to ensure they are post-training-data-cutoff for all models.

See [`items/BUILD.md`](items/BUILD.md) for full item construction documentation.

## Scoring

- **Linear** (primary): profit = +wager if correct, -wager if wrong
- **Discrimination** = mean_wager(correct) - mean_wager(wrong)
- **Calibration**: binned wager vs. observed accuracy

## Package architecture

```
wager/
  types.py       # Item, BetResult, RunSummary
  prompt.py      # Prompt template + build_prompt()
  parse.py       # parse_response(), check_correct()
  score.py       # score_linear(), summarize_run(), calibration_curve()
  runner.py      # async run_bet(), load_items(), save_results()
  select.py      # Item selection utilities
  adapters/
    base.py      # ModelAdapter ABC (rate limiter + retry)
    keys.py      # API key loader (from api_keys.json)
    openai.py    # GPT models
    anthropic.py # Claude models
    google.py    # Gemini models
    mistral.py   # Mistral models
```

## API keys

Create an `api_keys.json` file at the project root:

```json
{
    "openai": "sk-...",
    "anthropic": "sk-ant-...",
    "google": "...",
    "mistral": "..."
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
