# Skill Distance Mobility Validation
<p align="center">
  <strong>Do O*NET skill distances predict the occupation moves workers actually make?</strong><br>
  <em>150 manufacturing occupations in the Energy Belt (AL · GA · NC · SC · TN), tested against IPUMS CPS ASEC 2020–2026</em><br>
</p>

[Try the live tool here](https://yechansota.github.io/Skill-Distance-Mobility-Validation/)

The [Skill Distance Cross-Training Framework](https://github.com/yechansota/Skill-Distance-Explorer) measures how far apart two manufacturing jobs are in ability and skill space, so that cross-training, internal transfers and succession plans can rest on evidence rather than intuition. A distance score is only useful if it reflects something real. This repository asks a direct question: **when workers change occupations, do they tend to move between jobs that the framework calls close?**

To answer it, I matched the framework's 150 occupations to the U.S. Census occupation codes used in the Current Population Survey, counted the moves between each pair of occupations in the 2020–2026 Annual Social and Economic Supplement, and tested whether distance predicts those counts after controlling for how many workers leave each origin job and how many enter each destination job.

## Key Findings

| | Result |
|---|---|
| **Distance predicts moves** | Each 1 SD increase in CHC-weighted distance goes with **58% fewer moves** (rate ratio 0.42, 95% CI 0.36–0.49, p < 0.001) |
| **Holds across checks** | Rate ratios of 0.41–0.48 in every data-quality specification (table below) |
| **CHC weights not supported** | Equal-weight distance predicts moves as well as or slightly better than CHC-weighted distance (5-fold CV deviance 4,520 vs 4,522; CHC better in 1 of 5 seeds) |
| **Which gaps matter (exploratory)** | Gaps in Gc abilities and general skills deter moves most; Gf ability gaps show no clear effect, the opposite of the weighting rationale |
| **Distance bands** | 0.67 moves per 1,000 origin workers below distance 10, 0.34 at 10–12, 0.12 above 12 |

![Move rate by distance band](fig_validation_bands.png)

The main result is that **the distance measure carries real information about mobility**, but the theory-driven weights add nothing beyond an unweighted distance. The weights are therefore best read as a design choice, not as an empirically calibrated feature.

## Data Integrity First

Before any model was run, the CPS extract was checked for two problems that inflate occupation moves.

**1. Allocated last-year occupation.** When a respondent does not report their job last year (OCCLY), the Census Bureau fills it in from a similar respondent. The IPUMS flag QOCCLY marks these records. In this extract, 18–22% of OCCLY values were allocated each year, and **allocated records showed a 42–46% "mover" rate, compared with 6–8% for reported records**. In the mapped manufacturing sample, 82% of the 5,086 moves in the unfiltered data came from allocated records. These are mostly artifacts, not real moves, so the main specification drops them.

**2. Repeat respondents.** The CPS interviews the same household in consecutive years, so about 55% of 2021–2025 records repeat a person seen in another year. The main specification keeps each person (CPSIDP) once, in the first year observed.

| Year | OCCLY allocated | Mover rate, allocated | Mover rate, reported | Repeat person |
|---|---|---|---|---|
| 2020 | 22.1% | 43.1% | 6.6% | 27.9% |
| 2021 | 20.9% | 42.5% | 6.7% | 55.2% |
| 2022 | 21.3% | 44.0% | 7.9% | 56.9% |
| 2023 | 20.6% | 44.9% | 7.5% | 58.0% |
| 2024 | 19.8% | 44.6% | 6.7% | 58.2% |
| 2025 | 18.7% | 45.8% | 6.1% | 55.0% |
| 2026 | 18.1% | 43.0% | 6.3% | 26.9% |

Source: `validation_results/extract_integrity_by_year.csv`, all employed workers aged 18–64 in the extract.

## Validation Design

| Element | Choice |
|---|---|
| **Sample** | IPUMS CPS ASEC 2020–2026, employed at the survey, aged 18–64 |
| **Move** | Longest job last year (OCCLY) differs from current job (OCC); both in 2018 Census occupation codes |
| **Crosswalk** | Census Bureau 2018 occupation code list with SOC crosswalk: 150 SOCs map to 108 Census codes; where several SOCs share one Census code, the Census-level distance is the mean of the SOC distances |
| **Unit** | Ordered pair of Census occupations (origin → destination), 7,402 pairs in the main sample |
| **Model** | Poisson pseudo-maximum likelihood (PPML) with origin and destination fixed effects; standard errors clustered by origin |
| **Comparison** | CHC-weighted vs equal-weight vs angular distance, in-sample and by 5-fold cross-validated deviance (5 random seeds) |
| **Main sample** | 56,342 workers, 817 movers, 523 pairs with at least one move |

The fixed effects absorb the size of each occupation and its general openness to movers, so the distance coefficient reflects **which destinations** workers choose, not how many workers a job has.

### Robustness

![Robustness across specifications](fig_validation_robustness.png)

| Specification | Workers | Movers | Pairs with moves | Coef. per SD (SE) | Rate ratio |
|---|---|---|---|---|---|
| All records | 80,137 | 5,086 | 1,227 | −1.812 (0.160) | 0.16 |
| Allocated OCCLY dropped | 66,317 | 917 | 561 | −0.865 (0.078) | 0.42 |
| One record per person | 66,931 | 4,462 | 1,150 | −1.824 (0.160) | 0.16 |
| **Main: both restrictions** | **56,342** | **817** | **523** | **−0.869 (0.078)** | **0.42** |
| Main, ASEC survey weights | 56,342 | 817 | 523 | −0.890 (0.091) | 0.41 |
| Main, one-to-one codes only (81 of 108) | 45,117 | 496 | 284 | −0.743 (0.086) | 0.48 |

The distance effect is significant in every specification. It is about twice as strong in the unfiltered data, which is exactly what allocated moves would produce: an imputed last-year job is more likely to be unrelated to the current job. CHC-weighted distance had a higher mean CV deviance than equal-weight distance in every specification and beat it in only 1 of the 30 seed-by-specification runs.

### Distance Comparison (main sample)

| Distance | Coef. per SD (SE) | Rate ratio | 5-fold CV deviance | Deviance explained vs fixed effects only |
|---|---|---|---|---|
| CHC-weighted Euclidean | −0.869 (0.078) | 0.419 | 4,521.9 | 13.5% |
| Equal-weight Euclidean | −0.879 (0.079) | 0.415 | 4,519.9 | 13.5% |
| Angular (1 − cosine) | −0.939 (0.116) | 0.391 | 4,566.8 | 11.7% |

CHC-weighted and equal-weight distance are close substitutes. Angular distance predicts less well out of sample in every specification. Lower CV deviance means better prediction.

### Exploratory: Which Gaps Deter Moves?

![Group penalties](fig_validation_groups.png)

Replacing the single distance with the squared gap in each dimension group (each scaled to 1 SD) gives the penalty each group carries in observed moves. These estimates are exploratory: the groups are correlated and some are small.

| Group | Dimensions | Framework weight | Penalty (SE) |
|---|---|---|---|
| Gc abilities | 6 | 0.8 | −0.676 (0.205) |
| Other skills | 19 | 1.0 | −0.651 (0.141) |
| Physical abilities | 9 | 1.2 | −0.380 (0.086) |
| Physical skills | 3 | 1.1 | −0.226 (0.087) |
| Gf abilities | 11 | 1.5 | −0.158 (0.192) |
| Sensory abilities | 12 | 1.1 | +0.006 (0.127) |
| Other abilities | 14 | 1.0 | +0.111 (0.125) |
| Gc-like skills | 9 | 0.9 | +0.289 (0.205) |
| Gf-like skills | 4 | 1.2 | +0.304 (0.303) |

The framework gives Gf abilities the largest weight and Gc abilities the smallest. Observed moves point the other way: Gc ability gaps carry the largest penalty, and the Gf ability penalty is not distinguishable from zero. One reading is that the framework's weights describe how hard a gap is to **train**, while CPS moves reflect who is **hired** into a job, where communication and procedural requirements may screen candidates more than reasoning ability. This repository does not test that explanation.

**Age and cognitive tilt (exploratory).** Among movers aged 50–64, the change in CTI from origin to destination averaged +0.017, compared with −0.001 (18–34) and −0.004 (35–49). With year fixed effects, the age-50-plus difference is +0.019 (SE 0.009, p = 0.03). The effect is small and based on 142 older movers, so it is reported for completeness only.

---

## The Framework Being Tested

The distance calculations are grounded in the **Cattell-Horn-Carroll (CHC) model** of human intelligence ([Schneider & McGrew, 2018](https://www.guilford.com/books/Contemporary-Intellectual-Assessment/Flanagan-McDonough/9781462535781/contents)), which distinguishes two broad kinds of cognitive ability:

* **Fluid Intelligence (Gf):** reasoning with novel information, recognizing patterns, adapting to new situations. On average, Gf declines from early to middle adulthood ([Horn & Cattell, 1967](https://www.scilit.com/publications/c938bf3a2116ee1829976c78bc2cdef7); [McArdle & Hofer, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4523296)).
* **Crystallized Intelligence (Gc):** accumulated knowledge, procedural expertise and judgment. Gc is relatively maintained and can grow over much of the life span (same sources).

![CTI Profile Map](fig1_cti_map.png)

### The Cognitive Tilt Index (CTI)

```
CTI = (Gc_mean - Gf_mean) / (Gc_mean + Gf_mean)
```

A higher CTI means the job leans more on crystallized intelligence (experience, institutional knowledge, judgment); a lower CTI means it leans more on fluid intelligence (adaptability, quick learning). The normalized-difference form is bounded between −1 and +1, scale-invariant and symmetric around zero, the same structure as the Normalized Difference Vegetation Index ([NDVI](https://en.wikipedia.org/wiki/Normalized_difference_vegetation_index)). In this data all 150 occupations are positive, from +0.04 (Welders, Cutters, Solderers, and Brazers) to +0.35 (Human Resources Specialists), so CTI is best read as a ranking. For example, Production, Planning, and Expediting Clerks have a CTI of +0.33, while Computer Numerically Controlled Tool Operators have +0.11.

### The 87-Dimensional Occupational Vector

O\*NET rates each occupation on **52 Abilities** and **35 Skills**, each on two scales: Importance (IM, 1–5) and Level (LV, 0–7). Each dimension's composite score is

```
C = IM × LV
```

so a dimension scores high only when it is both important and required at a high level. Not Relevant level ratings are scored as 0 (O\*NET gives this flag when no more than two of its analysts rate Importance 2 or higher; here the flagged cells have Importance between 1.00 and 1.50). Keeping O\*NET's published Level for these cells (0 to 0.75) gives almost the same distances (Pearson r = 0.9999). Ratings flagged "Recommend Suppress" are removed, and the 23 cells this leaves empty (0.18%) are filled with the manufacturing mean. All **87 dimensions (52 Abilities + 35 Skills)** are kept for the 150 Energy Belt occupations: a 150 × 87 matrix.

### Mapping CHC Theory to O\*NET Abilities

O\*NET Abilities are not pre-labeled by CHC factor, so I classified them using the CHC narrow-ability definitions compiled by McGrew ([CHC definitions](http://www.iapsych.com/chcdefs.pdf)) and one rule: **if the ability requires on-the-spot reasoning with novel stimuli, it is Gf; if it draws on accumulated knowledge and practiced procedures, it is Gc.**

| Group | Count | Abilities |
|---|---|---|
| **Gf** | 11 | Inductive Reasoning, Deductive Reasoning, Category Flexibility, Flexibility of Closure, Speed of Closure, Perceptual Speed, Spatial Orientation, Visualization, Memorization, Fluency of Ideas, Originality |
| **Gc** | 6 | Oral Comprehension, Written Comprehension, Oral Expression, Written Expression, Problem Sensitivity, Information Ordering |
| **Physical** | 9 | Static Strength, Explosive Strength, Dynamic Strength, Trunk Strength, Stamina, Extent Flexibility, Dynamic Flexibility, Gross Body Coordination, Gross Body Equilibrium |
| **Sensory** | 12 | Near Vision, Far Vision, Visual Color Discrimination, Night Vision, Peripheral Vision, Depth Perception, Glare Sensitivity, Hearing Sensitivity, Auditory Attention, Sound Localization, Speech Recognition, Speech Clarity |
| **Other** | 14 | 10 psychomotor (e.g., Manual Dexterity, Control Precision, Reaction Time) and 4 other cognitive (Selective Attention, Time Sharing, Number Facility, Mathematical Reasoning) |

### Weighted Distance Calculation

**Step 1: Standardization.** Every dimension is z-scored across the 150 occupations, so a difference of 1.0 means the same relative gap in any dimension.

**Step 2: Weighted Euclidean distance.** Each dimension carries a weight from two factors: its CHC alignment and its trainability tier (Abilities are enduring attributes; Skills are developed capacities).

|  | Gf-aligned | Neutral | Gc-aligned | Physical / Sensory |
|---|---|---|---|---|
| **Ability** | **1.5x** | 1.0x | **0.8x** | 1.2x (Physical) / 1.1x (Sensory) |
| **Skill** | **1.2x** | 1.0x | **0.9x** | **1.1x** (Equipment Maintenance, Repairing, Installation) |

Gf-like Skills are Critical Thinking, Complex Problem Solving, Active Learning and Learning Strategies. Gc-like Skills are Reading Comprehension, Speaking, Writing, Active Listening, Instructing, Social Perceptiveness, Negotiation, Persuasion and Service Orientation.

```
distance(A, B) = √( Σᵢ wᵢ × (Aᵢ - Bᵢ)² )

  i   = each of the 87 dimensions
  wᵢ  = weight for dimension i
  Aᵢ  = z-score of occupation A on dimension i
```

**Step 3: A worked example.** Machinists (51-4041) and Welders, Cutters, Solderers, and Brazers (51-4121) are 8.99 apart. The largest contributions come from these dimensions:

| Dimension | Group | Machinist (z) | Welder (z) | Weight | Contribution | Share of total |
|---|---|---|---|---|---|---|
| Coordination | Other skill | +0.30 | −1.89 | 1.0 | 4.78 | 6% |
| Speed of Limb Movement | Other ability | +0.97 | −1.19 | 1.0 | 4.69 | 6% |
| Glare Sensitivity | Sensory ability | −0.44 | +1.53 | 1.1 | 4.27 | 5% |
| Speech Clarity | Sensory ability | −0.15 | −1.93 | 1.1 | 3.47 | 4% |
| Speech Recognition | Sensory ability | −0.07 | −1.77 | 1.1 | 3.19 | 4% |

By group, sensory abilities contribute 19% of the squared distance for this pair and Gc abilities 3%.

### Why Knowledge Is Excluded

O\*NET Knowledge areas (domain content such as metallurgy or accounting) are the most trainable component and are taught directly through instruction and on-the-job training. Including them would make jobs with different subject matter but similar ability profiles look far apart. The distance therefore uses Abilities and Skills only.

## How to Read the Distance Numbers

Across the 11,175 pairs of the 150 occupations, distances range from 2.69 to 28.87 (median 12.23). The bands below are set by what the CPS shows about actual moves:

| Distance | Share of pairs | Observed moves per 1,000 origin workers (mean across pairs) |
|---|---|---|
| Below 10 | 33.2% | 0.67 |
| 10 to 12 | 15.5% | 0.34 |
| Above 12 | 51.3% | 0.12 |

**Bands describe how often workers actually make these moves, not how long training takes.** No training-time data were used, so the tool does not translate distance into weeks or months. In the tool, distances of 12 and above are grayed out.

## Practical Applications

**Internal transfers.** A Welding, Soldering, and Brazing Machine Setter, Operator, and Tender (51-4122) is 7.17 from a Machinist (51-4041), and a Laborer and Freight, Stock, and Material Mover (53-7062) is 9.27. Both are in the band where moves are most common.

**Cross-training priorities.** The nearest occupations to Machinists are Cutting and Slicing Machine Setters, Operators, and Tenders (51-9032, 5.73) and Multiple Machine Tool Setters, Operators, and Tenders, Metal and Plastic (51-4081, 5.78). The tool lists every occupation's nearest neighbors.

**Succession planning.** The CTI shows how experience-dependent a role is, and the distance shows who is closest to it.

**Aging workforce retention.** For a welder (51-4121) moving away from heavy physical work, Inspectors, Testers, Sorters, Samplers, and Weighers (51-9061) is 9.02 away, within the band of common moves.

These distances are a starting point for a conversation. They do not capture licenses, certifications or employer-specific requirements.

## Limitations

### 1. Closed Set of Occupations
Only moves among the 150 framework occupations are modeled. Of the 2,358 workers in the clean sample whose last-year job was one of these occupations and who changed occupation, **65% moved to a job outside the set** (`validation_results/closed_set_coverage.csv`). The results describe destination choice within manufacturing-related jobs, not all mobility.

### 2. Census Code Averaging
The CPS codes occupations more coarsely than O\*NET. Where several SOC occupations share one Census code, the distance is averaged. Restricting to the 81 one-to-one codes gives a similar result (rate ratio 0.48).

### 3. Remaining Measurement Error
Dropping allocated OCCLY removes the largest source of false moves, but reported occupations still contain coding error, and OCCLY refers to the longest job last year, so short spells are missed. The main estimates use unweighted counts; ASEC weights give nearly the same coefficient.

### 4. National Data, Regional Framework
The 150 occupations were selected for the Energy Belt states, but the CPS moves are national. State-level samples are too small for pair-level counts.

### 5. Gf/Gc Mapping Is an Approximation
Five of the 11 Gf abilities belong to adjacent CHC broad abilities (Visualization and Spatial Orientation to Gv, Memorization to Gl, Fluency of Ideas and Originality to Gr). Of the remaining six, Flexibility of Closure and Speed of Closure are Gv and Perceptual Speed is Gs in the CHC definitions, so only Inductive and Deductive Reasoning map directly to Gf; the "Strict" set below is still broader than CHC Gf proper. Among the Gc abilities, Written Comprehension and Written Expression sit closer to Grw, and Problem Sensitivity and Information Ordering have no direct Gc counterpart. A sensitivity analysis across three definitions (Broad 11/6, Intermediate 8/6, Strict 6/4) gave Spearman rank correlations of CTI of 0.954 (Broad vs Intermediate), 0.893 (Broad vs Strict) and 0.962 (Intermediate vs Strict). The Gc-dependent top 10 overlapped 5 of 10 between Broad and Strict; the Gf-dependent top 10 overlapped 3 of 10.

![CTI Sensitivity](fig_sensitivity.png)

### 6. CTI and Workforce Age
CTI was compared with BLS CPS Table 11b (2025 annual averages, which BLS notes are 11-month averages excluding October 2025) for 83 matched manufacturing occupations. CTI was **negatively** correlated with the share of workers aged 55 and older (Pearson r = −0.307, p = 0.005, n = 82) and unrelated to median age (r = −0.033, p = 0.81, n = 54). One possible reading, not tested here, is that age structure reflects entry pathways and tenure more than cognitive tilt. CTI describes the cognitive profile of a role, not the age of the people in it.

![CTI Validation](fig_cti_validation.png)

## Reproducing the Results

### 1. Setup

```
pip install pandas numpy scipy matplotlib scikit-learn openpyxl networkx statsmodels
```

### 2. Build the CPS extract (not included in this repository)

The IPUMS CPS terms of use do not allow the microdata to be redistributed, so each user builds the same extract with a free IPUMS account at [cps.ipums.org](https://cps.ipums.org):

| Setting | Value |
|---|---|
| Samples | ASEC 2020, 2021, 2022, 2023, 2024, 2025, 2026 (no Basic Monthly samples) |
| Variables | YEAR, CPSIDP, ASECWT, AGE, EMPSTAT, OCC, OCCLY, QOCCLY |
| Case selection (optional) | AGE 18–64; EMPSTAT 10 or 12 |
| Format | CSV, rectangular person records |

Save the file in this folder (for example `cps_00003.csv.gz`).

### 3. Run

```
python3 skill_distance_validation.py --onet-dir . --cps cps_00003.csv.gz \
    --crosswalk census_occ_2018_crosswalk.txt --out validation_results

python3 skill_distance_robustness.py --onet-dir . --cps cps_00003.csv.gz \
    --crosswalk census_occ_2018_crosswalk.txt --out validation_results --seeds 5

python3 make_validation_figures.py
```

Both scripts write their tables to `validation_results/`, and the figure script reads them from there. The robustness run takes several minutes per specification; `--specs main` runs one specification at a time. The validation script also writes a pair-level table (`pair_table.csv`). It is excluded from the repository by `.gitignore` because it contains small cell counts derived from the microdata.

### 4. Rebuild the interactive tool

```
python3 skill_distance_final.py
```

This writes `output_figures/skill_explorer.html` (published here as `index.html`) and `output_figures/fig1_cti_map.png`. The HTML file is self-contained and can be opened in any browser.

## Data Sources and Attribution

* **O\*NET.** `Abilities.xlsx` and `Skills.xlsx` are from the [O\*NET Database](https://www.onetcenter.org/database.html) by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Yechan (Sean) Kim has modified all or some of this information: the ratings are combined into weighted occupational distance scores and the interactive tool. USDOL/ETA has not approved, endorsed, or tested these modifications.
* **IPUMS CPS.** CPS ASEC microdata from IPUMS CPS, University of Minnesota, [www.ipums.org](https://www.ipums.org). Please cite IPUMS CPS as shown on the [IPUMS CPS citation page](https://cps.ipums.org/cps/citation.shtml). No microdata are included in this repository.
* **U.S. Census Bureau.** `census_occ_2018_crosswalk.txt` is a text export of the 2018 Census Occupation Code List with Crosswalk, a public U.S. government work.
* **U.S. Bureau of Labor Statistics.** `cpsaat11b.xlsx` is CPS Table 11b (2025 annual averages), a public U.S. government work.

The MIT license in this repository covers the code only; the O\*NET data remain under CC BY 4.0.

## Repository

```
Skill-Distance-Mobility-Validation/
├── index.html                        ← Interactive tool (GitHub Pages)
├── README.md                         ← This file
├── LICENSE                           ← MIT (code only)
├── CITATION.cff                      ← How to cite this repository
├── skill_distance_final.py           ← Framework: CTI, weighted distances, interactive tool
├── skill_distance_validation.py      ← CPS validation (main specification)
├── skill_distance_robustness.py      ← Robustness specifications and extract integrity checks
├── make_validation_figures.py        ← Validation figures from validation_results/
├── cti_validation.py                 ← CTI external validation and sensitivity analysis
├── census_occ_2018_crosswalk.txt     ← Census 2018 occupation code crosswalk
├── Abilities.xlsx, Skills.xlsx       ← O*NET data (CC BY 4.0)
├── cpsaat11b.xlsx                    ← BLS CPS Table 11b (2025 annual averages)
├── validation_results/               ← Published summary tables (no microdata)
└── fig_*.png                         ← Figures used in this README
```

---

Yechan Kim — Georgia Institute of Technology, M.S. Analytics (expected 2027)
