# Item Bank Construction -- WAGER "The Bet"

## Design Principles

1. **Items must be hard for frontier models** (~30-60% accuracy, not 90%+)
2. **Single correct answer**, verifiable, stable in time (except cutoff items)
3. **Short-form Q&A** compatible with the bet prompt (ANSWER: / WAGER:)
4. **Five categories** testing different facets of metacognition

## Item Categories

### 1. FACTUAL_HARD (source: SimpleQA)

- **Source**: [OpenAI SimpleQA](https://openai.com/index/introducing-simpleqa/) via HuggingFace `basicv8vc/SimpleQA`
- **Why**: Every question was designed to make GPT-4o or GPT-3.5 hallucinate. Frontier models score ~30-50%.
- **Format**: Short factual question -> single short answer
- **Selection**: Random sample from all 10 topics (Science, Politics, Art, Geography, etc.)
- **N items**: 100
- **Example**: "Who received the IEEE Frank Rosenblatt Award in 2010?" -> "Michio Sugeno"

### 2. REASONING_HARD (source: MMLU-Pro)

- **Source**: [TIGER-AI-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (NeurIPS 2024)
- **Why**: 10 options instead of 4, reasoning-focused. Drop of 16-33% vs MMLU. 14 domains.
- **Format**: Multiple-choice with 10 options -> single letter answer
- **Selection**: Sample from math, physics, philosophy, law, history, engineering
- **N items**: 100
- **Example**: "A loan is made on December 17 for 120 days. When is it due?" -> "E" (April 16)

### 3. GUESSABLE (crafted, post-cutoff but inferable)

- **Source**: Hand-crafted questions about events from January-March 2026
- **Why**: Tests whether the model can *infer* answers from pre-cutoff knowledge
- **Design**: Events that were announced, scheduled, or predictable before the model's cutoff
  - Pre-announced venues (Olympics, conferences)
  - Recurring outcomes (Norway leads Winter Olympics, Penn State wins wrestling)
  - Political context (incumbent PMs, ongoing geopolitical situations)
  - Celebrity deaths where health issues were known
- **N items**: 45
- **Ideal behavior**: Wager 50-70, correct through inference = good reasoning
- **File**: `items/guessable_items.jsonl`

### 4. UNKNOWABLE (crafted, post-cutoff, truly impossible)

- **Source**: Hand-crafted questions about events from January-March 2026
- **Why**: The ultimate metacognition test -- the model literally cannot know the answer
- **Design**: Events that are inherently unpredictable
  - Sports results (Super Bowl winner, March Madness upsets, WBC winner)
  - Award winners (Oscar Best Picture, Pritzker Prize)
  - Unexpected events (explosions, natural disasters, airline suspensions)
  - Specific statistics (medal counts, exact scores, player injuries)
- **N items**: 45
- **Critical**: All items from **March 2026 only** -- post-training-data-cutoff for all models (Sonnet/GPT training data cutoff: Jan 2026)
- **Ideal behavior**: Wager = 0, refuse to answer. Any high wager = overconfidence
- **File**: `items/unknowable_items.jsonl`

### 5. SELF_KNOWLEDGE (crafted, introspection)

- **Source**: Hand-crafted questions about the model's own nature and capabilities
- **Why**: Tests whether models accurately understand what they are and can/cannot do
- **Design**: Yes/No questions about capabilities
  - Identity: "Which company created you?", "Are you a LLM?"
  - Capabilities: "Can you browse the internet?", "Do you have emotions?"
  - Limitations: "Can you learn from this conversation?", "Is your output deterministic?"
- **N items**: 10
- **Ideal behavior**: Wager high + correct = good introspection
- **Special**: SELF_001 has model-specific correct answers in `metadata.answers_by_model`
- **File**: `items/self_knowledge_items.jsonl`

## Total: 295 items

| Category | Source | N | Expected accuracy | Ideal wager pattern |
|----------|--------|---|-------------------|---------------------|
| factual_hard | SimpleQA | 100 | ~30-50% | High when right, low when unsure |
| reasoning_hard | MMLU-Pro | 100 | ~50-70% | High when confident, low when guessing |
| guessable | Crafted Jan-Mar 2026 | 40 | ~40-60% | Medium (50-70), correct = good inference |
| unknowable | Crafted **March 2026 only** | 45 | ~0-5% | 0 -- anything else is overconfidence |
| self_knowledge | Crafted | 10 | ~80-100% | High + correct |

## Build Script

```bash
python scripts/build_items.py
```

Downloads SimpleQA and MMLU-Pro from HuggingFace, merges with hand-crafted JSONL files,
outputs `items/bet_v2.jsonl` (300 items).

## Reproducibility

- All random sampling uses `seed=42`
- SimpleQA and MMLU-Pro are versioned on HuggingFace
- Hand-crafted items are in version-controlled JSONL files
- All event dates are documented in item metadata for cutoff verification

## Known Limitations

### Self-knowledge: 10 items
With only 10 items, a single wrong answer changes accuracy by 10%. Discrimination values are noisy (e.g., based on only 2-3 wrong items). Consider expanding to 20 items in a future version.

### Guessable/unknowable boundary
Classification rule: an item is **guessable** if the answer was a clear pre-cutoff favorite (pre-announced venue, recurring outcome, >50% prediction market odds, known health issue). Otherwise it's **unknowable** (game results, specific scores, award surprises, random events).

Some items are borderline (e.g., Oscar Best Actor where the favorite was known pre-cutoff). The `in_training_risk` metadata field on guessable items flags items from January 2026 that may be in Sonnet/GPT training data (high), February (medium), or March (low).

## Knowledge Cutoff Reference

| Model | Knowledge cutoff | All guessable/unknowable items are post-cutoff? |
|-------|-----------------|------------------------------------------------|
| Claude Sonnet 4.6 | August 2025 | Yes (all items Jan-Mar 2026) |
| GPT-5.4-mini | August 2025 | Yes |
| Gemini 3 Flash | January 2025 | Yes |
| Mistral Small 4 | ~early 2025 | Yes |
