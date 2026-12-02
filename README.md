# Reproduction and Extension of Code Review Recommendation Using Structured Information Retrieval and Hybrid Dense Retrieval

This repository contains the implementation, experiments, evaluation
outputs, and tests for a reproduction and extension study of code review
recommendation using structured information retrieval and hybrid dense
retrieval.

> **Project scope:** Reproduction of a structured information-retrieval
> approach for code review recommendation, followed by experiments
> exploring dense retrieval and hybrid retrieval.

## Repository contents

  -----------------------------------------------------------------------
  Path                                Description
  ----------------------------------- -----------------------------------
  `src/`                              Project source code

  `experiments/`                      Experiment scripts and supporting
                                      experiment materials

  `results/`                          Generated evaluation outputs,
                                      predictions, reports, and other
                                      result artifacts

  `tests/`                            Project tests

  `requirements.txt`                  Python dependencies

  `requirements-torch-cpu.txt`        CPU-oriented PyTorch dependency
                                      specification

  `setup.ps1`                         PowerShell setup script

  `system_check.ps1`                  PowerShell environment/system check
                                      script

  `project_structure.txt`             Project structure reference
  -----------------------------------------------------------------------

Large `.csv` and `.npz` files under `results/` are tracked using **Git
LFS**.

## Research overview

The project investigates code review recommendation through information
retrieval, with an emphasis on comparing structured retrieval with dense
and hybrid retrieval approaches.

The repository includes artifacts for: - Structured information
retrieval and reproduction experiments. - Dense retrieval predictions
and embedding artifacts. - Hybrid retrieval and fusion outputs. -
Evaluation summaries, per-query results, diagnostics, and
ablation/weight-tuning artifacts. - Dataset and split audit outputs.

For the exact experimental protocol, configurations, metrics, and
interpretation of results, refer to the relevant files under
`experiments/` and `results/`.

## Requirements

-   Windows with PowerShell (the included setup and system-check scripts
    are PowerShell scripts).
-   Python installed and available as `python`.
-   Git.
-   Git LFS, required to retrieve the large result artifacts tracked
    with LFS.

The exact Python package versions are specified in the requirements
files.

## Setup

Clone the repository:

``` powershell
git clone https://github.com/ShivangDesai700/RevCom-Reproduction-Extension.git
cd RevCom-Reproduction-Extension
```

Install Git LFS if it is not already installed, then initialize it:

``` powershell
git lfs install
git lfs pull
```

Create and activate a virtual environment:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A separate CPU-oriented PyTorch requirements file is also provided:

``` powershell
pip install -r requirements-torch-cpu.txt
```

Use the dependency file appropriate to the environment. If the setup
script is intended to perform additional project-specific setup, review
and run it from the repository root:

``` powershell
Get-Content .\setup.ps1
```

You can inspect the system-check script and run it from the repository
root:

``` powershell
Get-Content .\system_check.ps1
.\system_check.ps1
```

## Running the project

The repository contains multiple experiment and evaluation components.
Their exact commands and required inputs may differ.

Start by reviewing the experiment files and their configuration or usage
instructions:

``` powershell
Get-ChildItem .\experiments -Recurse
Get-ChildItem .\src -Recurse
```

Run the relevant experiment or evaluation entry point from the
repository root, following the instructions and arguments documented in
that script. Do not assume that generated results can be reproduced
without the original input data and the required environment.

## Results

Generated outputs are organized under `results/`. They include
evaluation reports, prediction files, embedding artifacts, audit
outputs, and other experiment results.

Some result files are large and stored through Git LFS. To retrieve the
actual contents after cloning, make sure Git LFS is installed and run:

``` powershell
git lfs pull
```

If a CSV or NPZ file appears to contain a small text pointer instead of
its data, Git LFS may not have downloaded the corresponding object.

## Tests

The repository includes a `tests/` directory. From the activated virtual
environment, run:

``` powershell
python -m pytest
```

## Data and reproducibility

The `data/` directory is intentionally not included in this GitHub
repository. Any required input datasets must be obtained separately and
placed in the location expected by the relevant scripts/configuration.

Before running experiments, check the experiment instructions for
expected dataset paths, preprocessing requirements, and configuration
values. Results already committed under `results/` are provided as
generated artifacts; their presence does not by itself guarantee that
every experiment can be rerun without the original data.

## Version control notes

-   Large `.csv` and `.npz` result files are managed with Git LFS.
-   The local virtual environment, cache files, and `data/` directory
    are excluded from version control.
-   The project report PDF is not part of this repository.

## Repository

[GitHub:
RevCom-Reproduction-Extension](https://github.com/ShivangDesai700/RevCom-Reproduction-Extension)

## Citation and acknowledgement

If you use or build on this work, please cite the underlying code-review
recommendation research and acknowledge this reproduction/extension
project as appropriate. Add the formal bibliographic reference for the
original work here when its exact publication details are available.
