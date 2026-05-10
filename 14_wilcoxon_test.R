# ============================================================
# Read regional CSVs, add class label, merge, and run Wilcoxon
# ============================================================

# -------------------------------
# Inputs
# -------------------------------
region_names <- c(
  "north_america",
  "south_america",
  "central_america",
  "europe",
  "africa",
  "australia",
  "islands",
  "central_asia",
  "east_asia",
  "south_asia",
  "west_asia",
  "middle_east",
  "japan"
)

class_names <- c("A", "B", "A", "C", "D", "F", "F", "E", "E", "E", "E", "E", "E")
data_dir <- "comparison/geoglows_bc_comparison"

all_data <- vector("list", length(region_names))

for (i in seq_along(region_names)) {
  region <- region_names[i]
  class_ <- class_names[i]
  path <- file.path(data_dir, paste0(region, ".csv"))

  df <- read.csv(path, stringsAsFactors = FALSE)
  df$class <- class_
  all_data[[i]] <- df
}

kge_data <- do.call(rbind, all_data)


cl = "B"
dfc <- kge_data[kge_data$class == cl, , drop = FALSE]
wilcox.test(dfc$kge_org, dfc$kge_rbc, alternative = "two.sided", paired=TRUE)
t.test(dfc$kge_org, dfc$kge_rbc)



wilcox.test(dfc$kge_org, dfc$kge_rbc, alternative = "greater", paired=TRUE)
wilcox.test(dfc$kge_org, dfc$kge_rbc, alternative = "less", paired=TRUE)


