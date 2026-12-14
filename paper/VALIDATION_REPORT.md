# Validation Report: "Transformer-Based Dynamic Price Elasticity Modeling With Customer Behavioral Signals Under Sparse Sales"

Batch A10-04, Dept. of CSE, Mohan Babu University. Report date: 14 Dec 2026.
Every check below is reproducible with the scripts in this folder.

## 1. Plagiarism / originality

| Check | Result |
|---|---|
| Verbatim 8-word overlap with base paper (Guo & Zhang, IEEE Access 2025) | **0.00%** |
| Verbatim 8-word overlap with students' approved abstract (MBU A10-04) | 0.14%: department/university name only |
| Verbatim 8-word overlap with Review-0 slides | 0.19%: department/university name only |
| Live web search of the paper's most distinctive sentences (5 searches) | No matching text found online |
| Related-work text about other papers | Written in our own words; each paper cited |
| Stock phrasing ("paper is organized as follows…") | Rewritten |

**Still required:** run the institution's Turnitin / iThenticate report before submission. Tools in this
environment cannot access those databases. The checks above make a high similarity score very unlikely.
AI assistance is disclosed in the Acknowledgment, as IEEE policy requires.

## 2. Reference verification (23 references in the 6-page version)

Each reference was checked against an external source (publisher page, DOI record, arXiv, DBLP/ACL Anthology,
RePEc or PMLR) for authors, title, venue, volume, issue, pages and year. All match.
The base paper was verified from its PDF.
Five references were added after the literature check because a reviewer would expect them:
Safonov (2024), Bach et al. (2025), Garg et al. (2026), Amano et al. (CEPR DP16933) and Martínez-de-Albéniz et al. (POM 2020).
The novelty claim was narrowed to what remains true after these papers are taken into account.

## 3. Numbers and claims (`python paper/verify_claims.py` → 98/98 pass)

Every number in the abstract and text is checked automatically against the raw results files, and every method
detail against the code and config: dimensions, hyperparameters, simulator settings, data split sizes and parameter
counts. Checking found and fixed these:
- the macro-F1 range in the text (0.29 corrected to 0.27)
- a false statement about attention (replaced with the measured result)
- a wrong statement about neutral-class errors (replaced with confusion-matrix figures)

## 4. IEEE formatting (`python paper/format_audit.py` → 40/40 pass)

Length: **5 pages** in Word (limit 6), with body text kept at IEEE's 10 pt. The length was met by cutting content, not by shrinking type or margins.

- **Page:** US Letter; margins 0.75 in top/bottom and 0.625 in sides; single-column title block; two-column body with a 0.25 in gap; full-width wide figure and tables.
- **Type:** Times New Roman throughout; title 22 pt; body 10 pt; captions and references 8 pt.
- **Headings:** Roman-numbered upper-case sections; subsection letters restart in each section; unnumbered end matter (Data and Code Availability, Acknowledgment, References).
- **Abstract and index terms:** 249 words with no citations or equations; 9 index terms in alphabetical order.
- **Tables:** 3 tables numbered in order, each cited in the text before it appears; captions above; booktabs rules with no vertical lines.
- **Figures:** 2 figures numbered in order and cited; captions below; at least 300 dpi (427 and 389 dpi).
- **Equations:** 4 native Word equations, numbered (1)–(4); all equation references resolve.
- **References:** IEEE style, numbered in order of first citation; every one cited.
- **Hygiene:** no leftover LaTeX or build markers; no stray paragraphs; American spelling; spell-check clean.

## 5. Placeholders the authors must fill in (deliberately left)
1. `[corresponding e-mail]`: title block.
2. `[repository URL]`: Data and Code Availability (public GitHub repository, ideally with a Zenodo DOI).

## 6. Recommended before journal submission
- Run `make rees46` and add a short real-data subsection; reviewers will ask for one.
- Add conformal calibration of the uncertainty intervals and a class-balanced loss (both are listed as limitations in the paper).
- The 6-page version suits IEEE conferences. A journal version (e.g., IEEE Access) would need author biographies with photos and can restore the detail cut for length.
