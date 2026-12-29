# csublineola-genome-virulence (v2.0.0)

Reproducible haploid-audited analysis of RAD-seq marker profiles, 140-isolate geographic structure, pairwise comparable-locus overlap diagnostics, virulence-profile concordance, tie-aware nearest-neighbour prediction, and isolate-panel design in *Colletotrichum sublineola*.

## Core analytical workflow

1. **Genotype symbol audit & haploid representation**
   - Audits every genotype call in the 7,398-marker HapMap export, verifies recorded `No. of NN` counts, and quantifies heterozygous/mixed two-base calls (`H_obs`) across loci, RAD-tag physical windows, and isolates.
   - Masks all mixed two-base calls as missing and computes pairwise haploid allele-mismatch distance across jointly callable unambiguous loci (`AA`, `CC`, `GG`, `TT`).
   - Evaluates a pre-specified hierarchy of panels:
     - `haploid_primary`: `H_obs <= 10%`, post-mask missingness `< 40%`, haploid MAF `> 0.05` (1,018 loci across 441 scaffolds)
     - `haploid_strict_het5`: `H_obs <= 5%`, post-mask missingness `< 50%`, haploid MAF `> 0.05` (924 loci across 406 scaffolds)
     - `haploid_broad_het10`: `H_obs <= 10%`, post-mask missingness `< 50%`, haploid MAF `> 0.05` (2,078 loci across 650 scaffolds)
     - `haploid_radtag_thinned`: 1 SNP per <= 120 bp coordinate window thinned from `haploid_primary` (752 loci across 441 scaffolds)
     - `haploid_refilter161`: literal `< 10%` post-mask missingness refilter (161 loci; documents resolution loss and ties)
     - `fixed1135_masked`, `legacy1135_diploid`, `legacy1244_masked`, `legacy1244_diploid` (1,244-marker count-matched sensitivity reconstruction), `legacy400_masked`, and `legacy400_diploid` (400-marker low-missingness validation panel)
2. **Pairwise comparable-locus diagnostics**
   - Reports exact overlap distributions across all 9,730 (`n = 140`) and 435 (`n = 30`) pairs and runs dependence-aware unrestricted and within-origin isolate-label QAP tests (20,000 permutations).
3. **Geographic marker structure (`n = 140` primary, `n = 138` sorghum-only sensitivity, `n = 30` matched comparison)**
   - Separates `geographic_origin` (`GA = 28, NC = 6, PR = 87, TX = 19`) from `source_host` (`Sorghum = 138, Johnsongrass = 2`).
   - Runs one-way PERMANOVA (20,000 permutations) and PCoA with full positive/negative eigenvalue accounting.
   - Independent R `vegan` cross-validation (`scripts/cross_check_vegan.R`) executes `vegan::adonis2` and `vegan::betadisper` + `vegan::permutest` (spatial median on raw and Lingoes-corrected distances, plus centroid on raw distances). The supplied R script applies the small-sample bias adjustment (`bias.adjust = TRUE`) to each dispersion analysis.
4. **Matched 30-isolate phenotype concordance, pathotype separation, tie-aware kNN prediction, and panel design**
   - Pearson/Spearman matrix concordance (unrestricted and within-origin 20,000-permutation nulls), pathotype separation (4 within-pathotype pairs vs 431 between-pathotype pairs), tie-aware leave-one-out kNN prediction (`k = 1` inferential target + leave-one-out host-majority baseline), and farthest-first marker-space panel construction/augmentation.

## Installation & Tests

```bash
conda env create -f environment.yml
conda activate csub_snp_virulence
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Usage

```bash
csub-snp-virulence \
  --hapmap /path/to/S2_7398_source.hmp.txt \
  --output /path/to/output_dir \
  --mode full \
  --seed 1729
```

Use `--mode fast` (1,000 permutations) for quick verification or `--mode full` (20,000 permutations) for the core analysis suite. The code archive covers the core analyses (base seed 1729; within-origin overlap, concordance, and nearest-neighbour permutations use seed + 1). Supplementary Data S1 also reports separate verification analyses, including the `vegan` development-version comparison.

### Independent R `vegan` Cross-Validation

```bash
Rscript scripts/cross_check_vegan.R \
  --matrices-dir /path/to/output_dir/matrices \
  --metadata data/isolate_metadata_140.csv \
  --virulence data/Prom_Anthracnose_Diversity_Data_2024.csv \
  --output-dir /path/to/output_dir/vegan_crosscheck \
  --perms 19999 \
  --seed 1729
```

## Data Sources

- Prom LK, Ahn EJS, Perumal R, Cuevas HE, Rooney WL, Isakeit TS, Magill CW (2024a). *Journal of Fungi* 10(1):3. DOI: `10.3390/jof10010003`.
- USDA Ag Data Commons (2024b): DOI `10.15482/USDA.ADC/25988122.v1`.

## License

MIT License. See `LICENSE`.
