# Olabode Ajayi - Individual Final Project Report

The human-readable report is [olabode-ajayi-final-project.pdf](./olabode-ajayi-final-project.pdf).
The editable version is [olabode-ajayi-final-project.Rmd](./olabode-ajayi-final-project.Rmd);
keep its [figures](./figures/) folder alongside it when moving or sharing it.
The [presentation script](./presentation-script.md) and its
[PDF version](./presentation-script.pdf) summarize the problem, approach,
results, and interpretation.
The report summarizes the autoencoder and explainability workflow and its measured
reconstruction results from `autoencoder_2026-11-30` (revision `801a65b`).
The report also distinguishes Olabode's Git-attributed commits from code and
metrics introduced under the EC2 `Ubuntu` account.

The corresponding focused source snapshot is in
[`../Code/`](../Code/README.md).

To render the editable report from this folder, install R and the R packages
`rmarkdown` and `knitr`, plus Pandoc. For PDF output, a LaTeX installation is
also required. HTML is the default output:

```r
rmarkdown::render("olabode-ajayi-final-project.Rmd")
rmarkdown::render("olabode-ajayi-final-project.Rmd", output_format = "pdf_document",
                  output_file = "olabode-ajayi-final-project-edited.pdf")
```

The second command uses a different filename to preserve the original PDF.
