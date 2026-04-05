# LLM Betting Enricher

A "two-brain" architecture that combines **XGBoost statistical predictions** with **Claude LLM reasoning** for sports betting analysis. The LLM enrichment layer adjusts model probabilities based on contextual factors that statistical models cannot capture.

## Architecture

```
Match Data ──> XGBoost (Repo 3) ──> Base Prediction (62% home)
                                          |
                                          v
Context (injuries, weather) ──> Claude API ──> Adjusted Prediction (67% home)
                                                      |
                                                      v
                                              Kelly Sizing (Repo 4)
                                                      |
                                                      v
                                              Portfolio Optimizer (Repo 5)
```

## What Claude Analyzes

| Factor | Example | Impact |
|--------|---------|--------|
| Injuries | Goalkeeper out | +3-5% for opponent |
| Weather | Heavy rain | Favors physical teams |
| Motivation | Derby match | Unpredictable boost |
| Calendar | Champions League in 3 days | Rotation risk -2% |
| Historical | No away win since 2021 | Psychological factor |

## Why LLM as Enrichment, Not Predictor

Research shows (SportQA 2024, LLM-as-a-Prophet 2025) that LLMs alone are poor predictors. But as a reasoning layer on top of statistical models, they excel at synthesizing unstructured information. The pick-ems agent placed top 5.5% of ESPN users using this approach.

## Quick Start

```bash
pip install -r requirements.txt

# Demo without API key (simulated response)
python enricher.py

# Full pipeline demo
python pipeline.py

# With real Claude API (requires API key)
cp .env.example .env
# Edit .env with your Anthropic API key
python enricher.py
```

## What I Learned

- Prompt engineering for structured JSON outputs
- API integration with the Anthropic SDK
- The "two-brain" architecture pattern (statistical + LLM)
- Why LLMs work better as enrichment layers than standalone predictors
- Temperature control for deterministic vs creative outputs

## References

- QuantIntelli — XGBoost + Gemini RAG hybrid architecture
- stevekrenzel/pick-ems — Top 5.5% ESPN with LLM reasoning
- SportQA (2024) — LLM benchmarks on sports prediction
- LLM-as-a-Prophet (2025) — LLM forecasting limitations

## License

MIT
