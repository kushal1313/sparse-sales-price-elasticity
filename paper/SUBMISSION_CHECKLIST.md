# Before submitting the paper

**Build:** upload the `paper/` folder to Overleaf and compile `main.tex` (IEEEtran). For IEEE Access, download
the IEEE Access LaTeX template and paste in the same `\input{...}` files; nothing else changes.
`preview.pdf` is only a local preview.

## Must do
1. **Authors and affiliations**: replace the placeholders in `main.tex`. List everyone who made a real
   contribution (design, code, experiments, writing) and nobody who didn't. IEEE treats wrong authorship as misconduct.
2. **AI-use disclosure**: IEEE requires AI-generated text, code or figures to be disclosed in the
   Acknowledgment, naming the tool and the parts it produced. Fill in the stub in `sec_results.tex`.
3. **Check every reference**: open each DOI/URL in `refs.bib` and confirm the authors, year and pages.
4. **Re-run to confirm numbers**: `make sweep && python -m elasticity.seeds && python -m elasticity.paper_tables`.
   All tables are generated from `artifacts/results/`, so text and tables must match after a re-run.
   If the numbers shift, update the prose numbers in `sec_results.tex` and `abstract.tex`.
5. **Plagiarism check** (Turnitin/iThenticate) before submitting. Keep similarity low, especially against the base paper.
6. **Release the code** (public GitHub repo + Zenodo DOI) and cite it in the paper; reviewers check reproducibility.

## Strongly recommended (what reviewers will ask for)
- **Real-data experiment**: run `make rees46` and add a short subsection with the label-based results. This addresses limitation (ii).
- **Calibrated uncertainty**: add conformal calibration of the MC-dropout intervals (current 90% intervals cover only ~20%).
- **Class-balanced / ordinal loss** for the 3-class head (it currently never predicts "neutral" with dense data).

## Where to submit (realistic)
The main finding is solid: behavioural learning roughly halves the error of sales-based estimation.
The Transformer-vs-RNN margin is small, though, and all evaluation is simulated. That fits a
**Scopus-indexed IEEE/Springer conference** (e.g. an IEEE conference on computing/data science, published in
IEEE Xplore) better than IEEE Access on a first attempt. Adding the REES46 experiment and calibrated uncertainty
would make a journal submission (IEEE Access, Expert Systems with Applications) much more defensible.
Do not submit to two venues at once.
