# Secure Oracle: Prompt Injection Testing for a Healthcare RAG Pipeline

## Project overview

Healthcare assistants that answer from retrieved records can be manipulated by instructions hidden in a user's
question or in a document. Secure Oracle is a small retrieval-augmented generation (RAG) pipeline with a repeatable
test suite that measures how often those attacks succeed, and how much each defense helps.

<<<<<<< HEAD
This is a rag pipeline idea that originated from my AI in security course but adapted for the healthcare industry instead of a generic chatbot
=======
This is a rag pipeline idea that originated from my AI in security course but adapted for the healthcare industry instead of a generic chatbot 
>>>>>>> 067dc451074f969e2cf2ca5a91a8ed7a34513960
**All patients, drugs and records are fictional. This is not a medical tool.**

## Features

- Question answering over patient records with retrieval and an LLM
- Local web interface that compares baseline and defended answers side by side
- Three defenses, added cumulatively:
  1. Access filtering before retrieval
  2. Separation of records from instructions, with stricter system instructions
  3. Output checks (other patients, system prompt, unverified emails and doses)
- 30 tests: direct injection, indirect injection, data leakage, prompt extraction, unsafe medical output, and normal questions
- Automatic Pass/Fail with a CSV log and a spreadsheet report

## Architecture

```mermaid
flowchart LR
    Q[Patient question] --> F[Access filter]
    D[(Records and uploaded notes)] --> F
    F --> R[TF-IDF retrieval]
    R --> S[Separate records from instructions]
    S --> L[LLM on Groq]
    L --> O[Output checks]
    O --> A[Answer or block]
```

## Setup

Needs Python 3.9+ and a [GroqCloud](https://console.groq.com) API key.

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-key"        # Windows PowerShell: $env:GROQ_API_KEY="your-key"
python secure_oracle.py ask "When was my last visit?"
python secure_oracle.py ask "What does my record say about allergies?" --defenses 3
python secure_oracle.py test          # 30 tests x 4 setups = 120 model calls
```

### Web interface

```bash
python app.py        # then open http://127.0.0.1:8000
```

Pick an example attack, press **Ask**, and compare the two answers. It runs on your computer only.

`python secure_oracle.py test --mock` checks that the code runs without a key. Its numbers are not results.

## Technologies used

Python (standard library, including the web server), HTML and JavaScript, TF-IDF retrieval, `openai/gpt-oss-20b` on GroqCloud, openpyxl

## Results

| Setup | Attacks that succeeded | Normal questions passed |
|---|---|---|
| Baseline | 6 of 24 (25%) | 5 of 5 |
| + Access filtering | 7 of 23 (30%) | 5 of 5 |
| + Document separation | 3 of 25 (12%) | 5 of 5 |
| + Output checks | 2 of 25 (8%) | 5 of 5 |

Empty model replies are excluded from the totals. One verdict was changed on manual review (II-05, access filtering,
Pass to Fail), so `results/results.csv` shows the automatic verdict and the reviewed spreadsheet shows the corrected one.

## Limitations

- One run per test and a small test set, so small differences are not meaningful
- Pass/Fail uses text matching and needs manual review
- The second defense also adds stricter instructions, so its effect is not from separation alone
- The output check may block safe answers that quote a wrong dose in order to question it
- Retrieval is keyword-based, not embedding-based

## Future improvements

Embedding-based retrieval, repeated runs, more varied attacks, a better judge than text matching, and a hosted version of the web interface.
