# CE893 Generative AI project, {REG}

**Text-to-Cube on BIRD: prompt-engineering harness vs LoRA fine-tuning.** A small open-weight LLM (Qwen2.5-Coder
7B and 14B) answers questions about a database by writing Cube semantic-layer queries through a Google ADK agent.
The project compares the same agent with prompt engineering alone ("harness only") against the same agent with a
LoRA adapter, and tests how much of the prompt the adapter can take over.

Snapshot of GitHub repository `shamx9ir/msc-ce893`, commit `{COMMIT}`, packed on {DATE}.

## What is where

| Path | Contents |
|---|---|
| `report.pdf` | the final report, {REPORT} |
| `report-source/` | the LaTeX source of `report.pdf`: `main.tex`, the text file it inputs, `preamble.tex`, `references.bib`, `ce893.bst`, the template font and logo, `figures/`. Build with `latexmk -xelatex main.tex` (see `BUILD.txt`) |
| `code/` | all code, in the repository's own layout so every relative path works (see the table below) |
| `data/original/bird/` | the BIRD dev files of the five databases used for testing (formula_1, student_club) and harness tuning (superhero, toxicology, california_schools): `dev.json` (their questions, hints and gold SQL), `dev_tables.json`, and `dev_databases/<db>/` (SQLite file + BIRD's column descriptions). The 58 BIRD train databases behind the LoRA training data are not included, because they are several GB and were only needed once to build the 3,531 verified training pairs, which are included (`code/training_data*/`, `data/processed/lora_training/`); `data/source_and_licence.txt` gives the download link and the command to rebuild them |
| `data/processed/` | `test_questions.jsonl` (332 frozen test questions with gold SQL), `tune_questions.jsonl` (all 363 questions of the three harness-development databases; `splits/tune_ids.json` marks the 120-question subset used early on), `splits/`, and `lora_training/<adapter>/sft_tools_{train,val}.jsonl` (the exact LoRA training and validation files, with `split.json`) |
{MODELS_ROW}
| `data/source_and_licence.txt` | where every data file comes from, its licence, and how to get what is not included |

Inside `code/`:

| Path | Contents |
|---|---|
| `notebook/CE893_walkthrough.ipynb` | **start here**: guided walk through data, systems and results, runs from the stored results in about a minute without a GPU |
| `notebook/CE893_evaluation.ipynb` | compact notebook that recomputes every number and figure in the report |
| `harness/` | the ADK agent, tools, prompts, Cube client, evaluator (`evaluate.py`) and SQL-to-Cube translator |
| `scripts/` | data preparation, LoRA training (`make_sft.py`, `train_lora.py`), export to Ollama, and `make_submission.py` (built this ZIP) |
| `cube/` | Cube server project; `cube/model/*.yml` are the generated semantic-layer models of the five databases |
| `training_data/`, `training_data_sv3/` | the 3,531 execution-verified question to Cube query pairs (BIRD train) and their schema texts; `_sv3` adds the lookup steps used by the lookup LoRAs (`_sv2` is an earlier variant, not in the report) |
| `results/runs/` | stored output of every reported run: one line per question with the prediction, correctness and full tool trace |
| `results/training/` | LoRA settings and loss curves |
| `report/analysis.py`, `report/make_figures.py` | every number and figure of the report, computed from `results/` |
| `app/` | demo app (A2UI + Highcharts) |
| `tests/` | end-to-end tests with a scripted stand-in for the model |
| `README.md`, `docs/README_technical.md` | the repository README and the detailed technical notes |

## Names used in file and folder names

The report calls the systems by what they do; some files use short development names:

| Name | Meaning |
|---|---|
| `sv` | **search_values**, the harness tool that looks up the exact values stored in the database (for example "Lewis Hamilton"). The sv retrains exist because the original adapters almost stopped calling it (7B: 3 of 332 test questions without hint, 14B: none). There is no "sv1" |
| no suffix (`training_data/`, `lora/qwen7b`, `qwen14b`, `-lean`, `-noschema`) | the original training data and adapters: 769 of the 3,531 training examples contain a search_values step. Report names: "LoRA, full prompt", "LoRA, lean prompt", "noschema LoRA" |
| `sv2` (`training_data_sv2/`, `qwen7b-sv2`) | second version of the lookup data: a search_values step before every text filter (2,386 of 3,531 examples) plus 312 recovery examples (misspelled value, empty result, search, retry). Trained for 7B only; no gain, because the adapter broke its tool-call format. Development only, **not in the report** |
| `sv3` (`training_data_sv3/`, `qwen7b-sv3`, `qwen14b-sv3`, `*-lean-sv3`) | sv2 plus second-filter recovery examples (480 recovery examples in total), trained with the `<tool_call>` tokens unfrozen (`train_lora.py --train-tokens`). Report name: **"lookup LoRA"** (full or lean prompt) |
| `lean`, `noschema` | prompt profiles: lean = no query guide, no tool schemas, compact schema; noschema = no schema at all (adapter also trained on synthetic questions about the two test databases) |
| `nohint` (run files) | BIRD's evidence hint hidden from the model. All results in the report are `test_nohint_*` runs |
| `nt` (run files, Ollama models) | an Ollama chat template that writes the tool schemas into the prompt literally, exactly as in training (`scripts/make_literal_tools_modelfile.py`); used for the sv3 adapters and, for a fair comparison, once for the original LoRA (`lora_nt`) |
| `pf` (run files) | a development check that pre-fills `<tool_call>` in the template; not in the report |

## Reproducing the results

**From the stored results (no GPU, about a minute).** Python 3.11+:

```
cd code
python -m venv .venv
.venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
pip install pandas sqlglot scipy matplotlib jupyter
jupyter notebook notebook/CE893_walkthrough.ipynb      then Run All
```

**Running the systems again (needs Python 3.11 or newer, Node.js 20+ and Ollama; training needs a 16 GB NVIDIA
GPU).** Check `python --version` first: the pinned packages (e.g. pandas 3.1) do not install on Python 3.10. In
a new terminal, activate the virtual environment again. The code expects the BIRD files in `code/data/bird/`;
copy them there once:

```
cd code
.venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate; create it first if needed: python -m venv .venv)
mkdir data
xcopy /E /I ..\data\original\bird data\bird        (macOS/Linux: cp -r ../data/original/bird data/bird)
pip install -r requirements.txt
```

`cube/model/` ships the models of all five databases; building DuckDB with only the two test databases, as
`code/README.md` does, is enough for the evaluation and the demo app (the other three cubes are then unused).

**Demo app and the LoRA systems.** The app lists every system and marks the ones whose Ollama model is not
installed. The harness-only systems need only `ollama pull qwen2.5-coder:7b` (or `:14b`). The LoRA systems
need the adapters from the separate weights download (`models/`), turned into Ollama models with
`code/scripts/export_ollama.py` (command in `models/README.md`; needs llama.cpp and the Hugging Face base model).

Then follow "Reproducing the results, 2." in `code/README.md` from the `build_duckdb.py` step (skip
`download_bird.py`). The LoRA training files that `make_sft.py` writes are the ones in
`data/processed/lora_training/`.

## Not included, and why

| Item | Size | Why left out | How to get it |
|---|---|---|---|
| Base models Qwen2.5-Coder-7B/14B-Instruct | 15 to 30 GB each | third-party weights, too large | Hugging Face `Qwen/Qwen2.5-Coder-7B-Instruct`, `-14B-Instruct`; Ollama `qwen2.5-coder:7b`, `:14b` |
| Merged/quantised Ollama exports of the adapters | tens of GB | too large; rebuilt exactly from `models/lora/` | `code/scripts/export_ollama.py` (see `models/README.md`) |
| BIRD train databases | several GB | too large; only needed to rebuild `training_data/` from scratch | `https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip` (see `data/source_and_licence.txt`) |
| Other BIRD dev databases | about 1.4 GB | not used by the project | `code/scripts/download_bird.py` |
| Generated DuckDB file, `node_modules/` | | rebuilt by the commands above | |
