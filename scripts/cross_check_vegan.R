#!/usr/bin/env Rscript
# Independent R vegan cross-validation for PERMANOVA (adonis2) and PERMDISP (betadisper + permutest)
# Usage: Rscript scripts/cross_check_vegan.R --matrices-dir <dir> --metadata <csv> --virulence <csv> --output-dir <dir> [--perms 19999] [--seed 1729] [--panel haploid_primary]

suppressPackageStartupMessages(library(vegan))

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default = NULL) {
  idx <- which(args == flag)
  if (length(idx) == 0 || idx[1] == length(args)) return(default)
  args[idx[1] + 1]
}

mat_dir <- get_arg("--matrices-dir")
meta_path <- get_arg("--metadata")
vir_path <- get_arg("--virulence")
out_dir <- get_arg("--output-dir")
nperm <- as.integer(get_arg("--perms", "19999"))
seed <- as.integer(get_arg("--seed", "1729"))
only_panel <- get_arg("--panel", NULL)

if (is.null(mat_dir) || is.null(meta_path) || is.null(vir_path) || is.null(out_dir)) {
  stop("Required arguments: --matrices-dir, --metadata, --virulence, --output-dir")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
capture.output(sessionInfo(), file = file.path(out_dir, "R_vegan_sessionInfo.txt"))

meta140 <- read.csv(meta_path, stringsAsFactors = FALSE)
vir30 <- read.csv(vir_path, stringsAsFactors = FALSE)
idx138 <- which(meta140$source_host == "Sorghum")
idx30 <- match(vir30$isolate_id, meta140$isolate_id)
idx28_in30 <- which(meta140$geographic_origin[idx30] != "NC")

csv_files <- sort(list.files(mat_dir, pattern = "_dist140\\.csv$", full.names = TRUE))
if (!is.null(only_panel)) {
  csv_files <- csv_files[basename(csv_files) == paste0(only_panel, "_dist140.csv")]
}
results <- list()
disp_rows <- list()

run_one <- function(panel_name, cohort_name, D_mat, grp_vec) {
  d_obj <- as.dist(D_mat)
  df <- data.frame(origin = factor(grp_vec))
  set.seed(seed)
  ad <- adonis2(d_obj ~ origin, data = df, permutations = nperm)
  bd_med_ba <- suppressWarnings(betadisper(d_obj, df$origin, type = "median", bias.adjust = TRUE))
  set.seed(seed); pt_med_ba <- permutest(bd_med_ba, permutations = nperm)
  bd_ling <- suppressWarnings(betadisper(d_obj, df$origin, type = "median", bias.adjust = TRUE, add = "lingoes"))
  set.seed(seed); pt_ling <- permutest(bd_ling, permutations = nperm)
  bd_cen_ba <- suppressWarnings(betadisper(d_obj, df$origin, type = "centroid", bias.adjust = TRUE))
  set.seed(seed); pt_cen_ba <- permutest(bd_cen_ba, permutations = nperm)

  for (lvl in levels(df$origin)) {
    ii <- which(df$origin == lvl)
    disp_rows[[length(disp_rows) + 1]] <<- data.frame(
      panel = panel_name, cohort = cohort_name, origin = lvl, n = length(ii),
      mean_dist_median_ba = mean(bd_med_ba$distances[ii]),
      sd_dist_median_ba = sd(bd_med_ba$distances[ii]),
      median_dist_median_ba = median(bd_med_ba$distances[ii]),
      mean_dist_centroid_ba = mean(bd_cen_ba$distances[ii]),
      stringsAsFactors = FALSE
    )
  }
  data.frame(
    panel = panel_name, cohort = cohort_name, n = nrow(D_mat), n_groups = length(levels(df$origin)),
    vegan_adonis2_F = as.numeric(ad$F[1]), vegan_adonis2_R2 = as.numeric(ad$R2[1]), vegan_adonis2_p = as.numeric(ad$`Pr(>F)`[1]),
    permdisp_med_ba_raw_F = as.numeric(pt_med_ba$tab$F[1]), permdisp_med_ba_raw_p = as.numeric(pt_med_ba$tab$`Pr(>F)`[1]),
    permdisp_med_ba_lingoes_F = as.numeric(pt_ling$tab$F[1]), permdisp_med_ba_lingoes_p = as.numeric(pt_ling$tab$`Pr(>F)`[1]),
    permdisp_cen_ba_F = as.numeric(pt_cen_ba$tab$F[1]), permdisp_cen_ba_p = as.numeric(pt_cen_ba$tab$`Pr(>F)`[1]),
    permutations = nperm, vegan_version = as.character(packageVersion("vegan")), stringsAsFactors = FALSE
  )
}

for (f in csv_files) {
  p <- sub("_dist140\\.csv$", "", basename(f))
  D140 <- as.matrix(read.csv(f, row.names = 1, check.names = FALSE))
  results[[length(results) + 1]] <- run_one(p, "all140_geography", D140, meta140$geographic_origin)
  results[[length(results) + 1]] <- run_one(p, "sorghum138_geography", D140[idx138, idx138], meta140$geographic_origin[idx138])
  D30 <- D140[idx30, idx30]
  results[[length(results) + 1]] <- run_one(p, "phenotyped30_geography", D30, meta140$geographic_origin[idx30])
  results[[length(results) + 1]] <- run_one(p, "phenotyped28_noNC", D30[idx28_in30, idx28_in30], meta140$geographic_origin[idx30][idx28_in30])
}

vir_csv <- file.path(mat_dir, "virulence_hamming_30.csv")
if (file.exists(vir_csv)) {
  Dv30 <- as.matrix(read.csv(vir_csv, row.names = 1, check.names = FALSE))
  results[[length(results) + 1]] <- run_one("virulence_hamming_18hosts", "phenotyped30_geography", Dv30, meta140$geographic_origin[idx30])
  results[[length(results) + 1]] <- run_one("virulence_hamming_18hosts", "phenotyped28_noNC", Dv30[idx28_in30, idx28_in30], meta140$geographic_origin[idx30][idx28_in30])
}

write.csv(do.call(rbind, results), file.path(out_dir, "vegan_adonis2_betadisper_crosscheck.csv"), row.names = FALSE)
write.csv(do.call(rbind, disp_rows), file.path(out_dir, "vegan_betadisper_group_distances.csv"), row.names = FALSE)
cat("Cross-validation complete.\n")
