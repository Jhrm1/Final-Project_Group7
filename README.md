# AstroConcepts NLP Final Project

This repository is organized around the four project deliverables described in
the course instructions. The proposal PDFs are in `Group-Proposal/`; the
project report and presentation folders are ready for their final documents;
and all software, data fixtures, documentation, and tests are in `Code/`.

## Repository structure

```text
.
├── Group-Proposal/                 # Group proposal PDFs
├── Final-Group-Project-Report/     # Final report source and PDF
├── Final-Group-Presentation/       # Presentation source and PDF
├── Code/                           # Application, experiments, docs, and tests
│   ├── README.md                   # Setup, run order, scripts, and test guide
│   ├── scripts/                    # Pipeline driver and experiment entry points
│   ├── src/astroconcepts/          # Shared Python package
│   ├── tests/                      # Unit and end-to-end smoke tests
│   ├── data/                       # Data instructions and local-data location
│   ├── examples/                   # Synthetic smoke-test fixtures
│   ├── reports/                    # Tracked example figures; generated outputs
│   ├── docs/                       # Technical documentation and QR assets
│   ├── pyproject.toml              # Python package and test configuration
│   └── requirements.txt            # Runtime dependencies
├── olabode-ajayi-individual-project/
│   ├── Code/                       # Olabode's individual contribution
│   └── Individual-Final-Project-Report/
├── hesham-mushtaq-individual-project/
│   ├── Code/                       # Hesham's individual contribution
│   └── Individual-Final-Project-Report/
├── jael-rojas-miquel-individual-project/
│   ├── Code/                       # Jael's individual contribution
│   └── Individual-Final-Project-Report/
├── kaipu-liu-individual-project/
│   ├── Code/                       # Kaipu's individual contribution
│   └── Individual-Final-Project-Report/
└── .github/                        # Repository automation
```

The report and presentation folders currently contain instructions only; add
the final Word/PDF report files to `Final-Group-Project-Report/` and the
PowerPoint/PDF presentation files to `Final-Group-Presentation/`. The proposal
folder contains the proposal PDFs already present in the project.

## Individual member deliverables

Each member has a dedicated folder with `Code/` and
`Individual-Final-Project-Report/` subfolders, following the course
instructions:

- [Olabode Ajayi](olabode-ajayi-individual-project/) -
  [report PDF](olabode-ajayi-individual-project/Individual-Final-Project-Report/olabode-ajayi-final-project.pdf),
  [editable report](olabode-ajayi-individual-project/Individual-Final-Project-Report/olabode-ajayi-final-project.Rmd),
  [code snapshot](olabode-ajayi-individual-project/Code/README.md)
- [Hesham Mushtaq](hesham-mushtaq-individual-project/) -
  [report PDF](hesham-mushtaq-individual-project/Individual-Final-Project-Report/heshammushtaq-final-project.pdf),
  [code](hesham-mushtaq-individual-project/Code/04_bert_finetune.py)
- [Jael Rojas Miquel](jael-rojas-miquel-individual-project/)
- [Kaipu Liu](kaipu-liu-individual-project/)

The individual folders hold each member's personal contributions. Keep the
shared application in the top-level `Code/`; place only that member's own
project code in their individual `Code/` folder. Each report folder should
contain a PDF of the member's report. Olabode's individual
folder now contains an autoencoder/explainability code snapshot from
`autoencoder_2026-11-30` and his report PDF. The report distinguishes
Git-attributed changes from shared code, explains the model and XAI methods
with equations, includes the autoencoder-specific results and figures, and
provides a scoped code-overlap calculation against the cited public reference.

## Project links and QR codes

The chatbot QR code opens local setup instructions; it does not point to a
publicly deployed application.

| GitHub repository | Streamlit chatbot setup |
|---|---|
| [Browse the main branch](https://github.com/Jhrm1/NLP_Final_Project/tree/main)<br><img src="Code/docs/images/github-branch-qr.png" width="160" alt="QR code for the main GitHub branch"> | [Open setup instructions](https://github.com/Jhrm1/NLP_Final_Project/blob/main/Code/README.md#streamlit-chatbot)<br><img src="Code/docs/images/streamlit-setup-qr.png" width="160" alt="QR code for the Streamlit chatbot setup instructions"> |

## Run the application and experiments

All Python commands are run from `Code/` so data, checkpoints, and reports are
created in the expected locations:

```bash
cd Code
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Start with the smoke workflow to verify the installed application:

```bash
python scripts/run_pipeline.py
```

For a full workflow, prepare the fixed data splits first if they are not
available, then run the requested training stages:

```bash
python scripts/01_split_data.py
python scripts/run_pipeline.py --mode full \
  --stages baselines eda rnn bert autoencoder --require-cuda
```

To run the Streamlit demonstration after preparing the trained model
artifacts:

```bash
streamlit run scripts/streamlit_app.py
```

Run the test suite from the same `Code/` directory:

```bash
python -m pytest -q
```

The [Code README](Code/README.md) explains the workflow stages, individual
programs, model artifacts, chatbot setup, and validation limits in detail.
Training requires the astronomy data cache and may require a CUDA-capable
machine; smoke tests use small fixtures and do not measure model quality.
