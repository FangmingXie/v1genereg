# CLAUDE.md

## Project

Mouse V1 L2/3 gene regulation analysis using ChromBPNet on ATAC-seq data from multiome (RNA+ATAC) experiments. Developmental timepoints: P6, P8, P10, P12, P14, P17, P21 (including dark-reared variants). Runs on UCLA Hoffman2 HPC cluster with GPU support.

## Repository Structure

```
v1genereg/
├── CLAUDE.md
├── README.md
├── LICENSE
├── .gitignore
├── scripts/                                     # pipeline shell scripts
├── archive/                                     # historical scripts (not actively used)
│   ├── test00/                                  # initial ChromBPNet test runs (toy data)
│   └── test01/                                  # L2/3 analysis pipeline (early version)
└── data/                                        # input data and results (gitignored)
    └── v1l23/                                   # L2/3 analysis data
        ├── ref/                                 # genome reference (mm10.fa, mm10.chrom.sizes)
        ├── peaks/                               # peaks_no_blacklist_10col.bed, output_negatives.bed
        ├── splits/                              # fold_0.json
        ├── fragments/                           # per-sample ATAC fragment files
        ├── bias_models/                         # trained bias models
        └── chrombpnet_models/                   # per-sample ChromBPNet model outputs
```

## Git Branches

- `main`: active development branch

## Git Configuration

- user.name: FangmingXie
- user.email: fmxie1993@gmail.com

## Environment

- Use this conda env to run this project: `chrombpnet_mt`

## .gitignore Notes

- `data/` (including `data/results/`), `logs/`, and `*.log` are gitignored

## Coding Styles

- Define all file paths (input and output files) in the beginning of each script as much as possible. Capitalize the variables that store these file paths.

**Simplify Relentlessly**: Remove complexity aggressively - the simplest design that works is usually best

#### Fail-Fast, No Fallbacks
- **No Silent Fallbacks**: Code must fail immediately when expected conditions aren't met.
- **Explicit Error Messages**: When something goes wrong, stop execution with clear error messages explaining what failed and what was expected.

### ⚠️ **IMPORTANT: Rewrite Project - Breaking Changes Encouraged**

**This project is under active development**, not a stable codebase with external dependencies. This means:

- **Breaking changes are encouraged** when they follow best practices
- **No backward compatibility constraints** - optimize for clean design
- **Clean organization** - each script has a single, clear purpose

## Claude Code Automation Rules
- When operating in Plan Mode, ALWAYS save the finalized implementation plan as a distinct markdown file under the `plan/` folder before concluding the turn.
- Never execute modifications while Plan Mode is toggled active.

## ⚠️ **IMPORTANT: Installing a package
- do not attempt to install new packages without asking permission explicitly. 
- before installing anything new, save a copy of the current package list under `env/`. 
- always try using conda first, and pip later. 