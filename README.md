# AI Customer Churn Intelligence App

A professional Streamlit-based churn intelligence application that combines analytics dashboards, multi-agent business logic, and an AI-powered churn Q&A layer.

## Overview

This project is designed to help teams:

- analyze churn patterns from customer datasets
- identify high-risk customer segments
- simulate retention risk scenarios
- surface business-friendly churn drivers
- ask natural-language questions about churn behavior
- generate practical retention recommendations

The app supports both a local analytics mode and an OpenAI-enhanced mode for richer AI responses.

## Key Features

- Executive churn dashboard with KPIs and charts
- Dataset upload for CSV and Excel files
- Multi-agent analysis pipeline
- Heuristic churn risk scoring
- High-risk customer watchlist and export
- AI analyst tab for churn-related questions
- Risk simulation studio for what-if scenarios
- Retention operations view with action recommendations
- Data quality profiling and feature grouping

## Project Structure

```text
ai-churn-chatbot/
|-- app.py
|-- rag_pipeline.py
|-- generate_dataset.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- churn.csv
`-- multi_agent/
    |-- orchestrator.py
    |-- agents/
    |   |-- data_agent.py
    |   |-- risk_agent.py
    |   `-- insight_agent.py
    `-- tools/
        |-- data_tools.py
        `-- risk_tools.py
```

## Multi-Agent Architecture

### `DataAgent`

- loads datasets
- normalizes column names and missing values
- validates required structure
- builds dataset profile and feature groups

### `RiskAgent`

- calculates heuristic churn risk scores
- assigns risk levels
- builds churn summaries and high-risk preview data

### `InsightAgent`

- converts analytical output into business-facing insights
- produces executive summary content
- generates recommended retention actions

### `MultiAgentOrchestrator`

- coordinates the end-to-end pipeline
- prepares data
- runs risk scoring
- builds final insight payload for the UI

## AI and RAG Layer

The `rag_pipeline.py` module provides two modes:

- `SimpleChurnEngine` for structured local analytics responses
- `OpenAIChurnEngine` for enhanced AI answers when `OPENAI_API_KEY` is available

It supports questions related to:

- churn rate
- high-risk customers
- churn drivers
- contract impact
- pricing impact
- tenure impact

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

### 3. Optional: enable OpenAI mode

Set your API key before launching the app:

```bash
set OPENAI_API_KEY=your_key_here
```

If no API key is available, the app will continue in local analytics mode.

## Expected Dataset

The app works best with churn-related data containing fields similar to:

- `Churn`
- `tenure`
- `MonthlyCharges`
- `Contract`
- `customerID`
- `SupportCalls`

Column names are normalized automatically where possible.

## Business Use Cases

- telecom churn analysis
- subscription retention monitoring
- early warning churn detection
- executive churn reporting
- retention planning for high-risk customers

## Suggested Next Improvements

- replace rule-based risk scoring with an ML model
- add customer 360 detail pages
- connect to CRM or support platforms
- track campaign outcomes
- add authentication and role-based access
- persist chat and analysis history in a database

## Demo Positioning

This project is ideal as:

- an academic AI project
- a portfolio-ready data + AI application
- a base for an industrial churn decision-support system
