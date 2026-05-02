# Deployment Guide

This project is designed for simple deployment as a Streamlit app.

## Local Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the app:

```bash
streamlit run app.py
```

## OpenAI Setup

If you want the OpenAI-enhanced AI analyst mode:

### Windows PowerShell

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
streamlit run app.py
```

If the API key is not set, the app still works in local analytics mode.

## Streamlit Community Cloud

### Recommended files

- `app.py`
- `requirements.txt`
- `README.md`
- `.gitignore`

### Deploy steps

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Select the repository and branch.
4. Set the main file path to `app.py`.
5. Add `OPENAI_API_KEY` in Streamlit secrets if needed.
6. Deploy the app.

## Deployment Notes

- Excel upload support requires `openpyxl`, which is already included in `requirements.txt`.
- If OpenAI mode fails, the app automatically falls back to local analytics mode.
- The current risk model is heuristic and suitable for demo or prototype use.

## Recommended Next Production Steps

- pin dependency versions
- add authentication
- move secrets to a secure secret manager
- persist analysis history in a database
- replace heuristic risk scoring with an ML model
