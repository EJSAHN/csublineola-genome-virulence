# Data sources

## Virulence matrix

`Prom_Anthracnose_Diversity_Data_2024.csv` contains the 30-isolate by 18-host resistant/susceptible matrix and pathotype assignments associated with Prom et al. (2024).

- Article DOI: `10.3390/jof10010003`
- USDA Ag Data Commons DOI: `10.15482/USDA.ADC/25988122.v1`
- License: CC BY 4.0

## Isolate metadata

`isolate_metadata_140.csv` contains isolate origin, collection site, and collection year. The FSP isolate assignments were transcribed from Table 2 of Prom et al. (2024). Site labels are standardized to short names; `Pioneer` denotes the Pioneer Seeds field in Georgia. The locations of JG-1 and JG-2 (Johnsongrass isolates from Corpus Christi, Texas) are from Methods section 2.2; their collection year was not reported and remains blank.

## Marker genotypes

The analysis requires the publication supplement `C_sublineola_140_isolates_7398_source_markers.hmp.txt`. An optional exact-recovery check uses `C_sublineola_140_isolates_400_low_missing_validation.hmp.txt`.

The source export contains 7,398 marker rows and one trailing non-marker summary row. The pipeline identifies and removes that summary row during input validation.
