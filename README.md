# csublineola-genome-virulence

Reproducible analysis of RAD-seq marker relatedness, geographic structure, virulence-profile concordance, and isolate-panel design in *Colletotrichum sublineola*.

## Analyses

- validation and filtering of a 7,398-marker HapMap table
- a primary 1,135-marker panel based on MAF > 0.05 and <10% missing calls
- 1,244-marker reported-count and 400-marker low-missingness sensitivity panels
- direct allele-sharing (IBS) distances
- Pearson and Spearman matrix-concordance tests
- pathotype-separation permutation tests
- exploratory multiscale graph correlation
- PERMANOVA, PERMDISP, and NC-exclusion sensitivity analyses
- nearest-neighbour prediction with unrestricted and origin-stratified null models
- isolate-panel coverage, farthest-first augmentation, and within-origin replication candidates

## Installation

```bash
conda env create -f environment.yml
conda run -n csub_snp_virulence python -m unittest discover -s tests -v
```

Alternatively:

```bash
python -m pip install .
```

## Usage

```bash
csub-snp-virulence \
  --hapmap /path/to/C_sublineola_140_isolates_7398_source_markers.hmp.txt \
  --validation-panel /path/to/C_sublineola_140_isolates_400_low_missing_validation.hmp.txt \
  --output /path/to/results \
  --mode full \
  --seed 1729
```

`--mode full` uses 20,000 permutations; `--mode fast` uses 1,000.

## Inputs

The public 30-isolate by 18-host virulence matrix and the 140-isolate metadata table are included under `data/`. Genotype files are not bundled with this repository. The source HapMap export contains 7,398 marker rows and one trailing non-marker summary row; the pipeline identifies and removes the summary row during input validation.

## Candidate-isolate outputs

The candidate table keeps two objectives separate. Marker-space coverage is based on distance to the nearest phenotyped isolate across the full panel. Replication-oriented ranking is based on distance to the nearest phenotyped isolate within the same geographic origin.

## Outputs

The pipeline writes CSV tables, distance matrices, filtered HapMap files, permutation distributions, software versions, execution logs, and SHA-256 checksums. Plotting and manuscript-generation code are not included.

## Data source

Prom LK, Ahn EJS, Perumal R, Cuevas HE, Rooney WL, Isakeit TS, Magill CW. 2024. Genetic Diversity and Classification of *Colletotrichum sublineola* Pathotypes Using a Standard Set of Sorghum Differentials. *Journal of Fungi* 10:3. DOI: `10.3390/jof10010003`.

USDA Ag Data Commons: `10.15482/USDA.ADC/25988122.v1`.

## Citation

Citation metadata are provided in `CITATION.cff`.

## License

MIT License. See `LICENSE`.
