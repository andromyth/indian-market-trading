# Indian Market Research

A research and decision-support application for Indian cash-equity markets. The project brings together market-data collection, analytical signals, historical research, prediction tracking and a Streamlit dashboard.

It is designed to help users examine market conditions and evaluate research outputs. **It does not place trades or submit orders.** All signals are informational and require independent review.

## Project capabilities

- **Market research dashboard** — explore selected equities, price history, technical context, market conditions and available company or market news.
- **Intraday research** — work with intraday market observations and generated research signals.
- **Delivery research** — analyse daily market and delivery information for next-session research.
- **Multi-source data handling** — use exchange-published information where available, with supplementary public or configured data providers clearly treated as separate sources.
- **Data-quality checks** — inspect coverage, missing observations, timestamps, consistency and source availability before relying on research outputs.
- **Historical analysis** — run backtests, review past observations and compare model or rule-based outputs with subsequent market outcomes.
- **Prediction tracking** — retain prediction records and evaluate them against later observed prices.
- **Paper-trading research** — simulate hypothetical decisions without sending orders to a broker.
- **Research utilities** — support data ingestion, historical preparation, audits, validation and model-development workflows.

The exact information available for a symbol or date depends on source coverage, market conditions and the locally configured data environment.

## How the application is organised

The repository contains several cooperating areas:

| Area | Purpose |
|---|---|
| Dashboard and pages | User-facing research, charts, history and review tools |
| Market-data layer | Retrieval, normalisation and source-aware handling of market information |
| Research and signal modules | Technical, market-context and model-assisted analysis |
| Historical and intraday processing | Preparation and quality checks for time-series data |
| Prediction and validation | Recording outputs and comparing them with later market observations |
| Automation and deployment | Supporting scheduled processing and application services |
| Tests and audit tools | Checking data contracts, calculations, persistence and application behaviour |

The dashboard is a research interface, not an execution terminal. Background processing and persistent storage may be configured separately from a local dashboard installation.

The Drive-only 5-minute replay that produces the frozen-bundle instability and P&L report is documented in [BACKTEST_5M.md](BACKTEST_5M.md).

## Data and research principles

1. **Source awareness:** exchange-published data, public archives and other providers are not interchangeable. Their provenance and limitations should remain visible.
2. **Point-in-time discipline:** historical analysis should use information that would have been available at the relevant decision time.
3. **No look-ahead:** a prediction must be recorded before its future outcome is used for evaluation.
4. **Explicit data readiness:** missing, stale or incomplete inputs should be treated as limitations, not silently represented as valid observations.
5. **Causal evaluation:** backtests should avoid using the same information both to generate and execute a historical signal.
6. **Measured performance:** historical results are research evidence, not a guarantee of future returns.
7. **Human oversight:** signals are decision-support outputs. Users remain responsible for interpreting them and making any trading decisions independently.

## Data sources and limitations

The application is designed to work with exchange-published market information and supplementary data sources where configured. Availability, historical depth, update frequency and permitted use vary by provider.

Public websites and third-party archives may change, impose rate limits, contain gaps or differ from broker and exchange observations. A successful download does not by itself establish that a dataset is complete or authoritative.

News, corporate-event and derivatives information may be unavailable for particular symbols or historical dates. Historical replay must not be interpreted as having access to a complete historical record of every input. Where a point-in-time replay capability is not available, the application should identify that limitation rather than substitute current information.

## Getting started

### Requirements

- Python 3.12 is the recommended runtime.
- A supported operating system and an internet connection for sources that are retrieved online.
- Sufficient local storage and memory for the historical data selected for research.

### Install and launch

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit in your browser.

The dashboard uses sectional Streamlit fragments for live updates: the desk clock, each desk workspace, paper trading, the champion screener, and the replay/history result panels rerun independently. During NSE hours the intraday slot table and the 5-minute screener grid refresh every 60 seconds, while their summary and chart sections refresh every 5 minutes. Changing the instrument, workspace, mode, or pressing the global Refresh intentionally reruns the full page so every section is rebound to the new selection.

Some features require separately configured data access or persistent storage. Configure these through an appropriate local environment or managed secret store. Do not put credentials, access tokens, private keys or private datasets in source files, screenshots, issue reports or public documentation.

## Testing and maintenance

The repository includes automated tests and dedicated audit/validation utilities. After changing data handling, signal logic or persistence behaviour, run the relevant tests before relying on the change.

Where the test dependencies are available:

```bash
python -m pytest -q
```

For deployment, use the repository's deployment and security guidance appropriate to the target environment. A local dashboard launch does not verify that remote data services, scheduled processing or persistent storage are configured correctly.

## Security and responsible use

- Keep credentials and private configuration outside version control.
- Use managed secrets or protected environment configuration for integrations.
- Do not commit account data, private datasets, model artifacts or generated production records unless their publication has been explicitly reviewed.
- Review third-party data terms before downloading, storing or redistributing datasets.
- Report suspected security vulnerabilities privately through the repository's supported reporting channel.
- Do not treat model classifications, probabilities, backtests or paper-trading results as investment guarantees.

**This project is for research and decision support only. It does not provide investment advice and does not execute trades.**

## Repository guidance

The source code is the authoritative description of current behaviour. Supporting documents in the repository cover selected architecture, data contracts, deployment and research workflows. Those documents may contain maintainer-facing operational detail and should not automatically be treated as public documentation.

For questions, defects or proposed improvements, use the repository's issue process. Avoid including credentials, personal data or confidential production information in public issues.
