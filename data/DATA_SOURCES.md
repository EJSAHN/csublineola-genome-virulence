# Data sources and provenance

## Virulence matrix (`Prom_Anthracnose_Diversity_Data_2024.csv`)
Published 30-isolate x 18-differential binary resistant/susceptible (R/S) reactions and pathotype assignments from:
- Prom LK, Ahn EJS, Perumal R, Cuevas HE, Rooney WL, Isakeit TS, Magill CW (2024a). *Journal of Fungi* 10(1):3. DOI: `10.3390/jof10010003`.
- Prom LK et al. (2024b). USDA Ag Data Commons, version 1. DOI: `10.15482/USDA.ADC/25988122.v1`.

All 540 R/S cells and 30 pathotype assignments match Prom et al. (2024a) Table 4 verbatim. The differential column `QL3 (IND)` preserves the published Table 4 and Results Section 3.2 label; discrepancies with Prom et al. (2024a) Methods (`RTx430`) and Table 1/catalog metadata (`BTx430`) are documented in the manuscript without silent relabelling.

## Isolate metadata (`isolate_metadata_140.csv`)
140-isolate collection metadata harmonised from Prom et al. (2024a) Table 2 and Methods Section 2.2, explicitly separating `geographic_origin` (`GA = 28`, `NC = 6`, `PR = 87`, `TX = 19`) from `source_host` (`Sorghum = 138`, `Johnsongrass = 2`; `JG-1` and `JG-2` originated from Johnsongrass in Corpus Christi, Texas) while retaining `collection_group_legacy` for full backward traceability.

## Genotype matrices
The 7,398-marker source HapMap table and derived panels are provided in Supplementary Data S2 with the manuscript submission. Pass the path to `S2_7398_source.hmp.txt` (and optionally the 400-marker validation panel) via CLI flags.
