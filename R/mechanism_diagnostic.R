#!/usr/bin/env Rscript
# Paper guide: Study 1; Tables 3 and 4
# Purpose: Compare within-pole and between-pole similarities, then document-score and latent correlations.
# Inputs / outputs: Synthetic corpus + cached vectors/indicators -> console diagnostics and mechanism_S_matrix.csv.

###############################################################################
# mechanism_diagnostic.R  —  mechanism diagnostic (Tables 3 and 4)
# -----------------------------------------------------------------------------
# Summarize centered-cosine similarities within and between indicator poles,
# compare PRO blocks across constructs, and contrast latent correlations with
# correlations among document-centroid scores. These are descriptive comparisons
# of the fixed indicator vocabulary and cached embedding.
#
# Run from the repository root: Rscript R/mechanism_diagnostic.R
###############################################################################

## Repository root (run from root, or export SEMWE_ROOT)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
## =============================
source(file.path(ROOT, "config.R"))

suppressMessages({library(word2vec); library(jsonlite)})

m   <- read.word2vec(PATH_W2V_EN)
ind <- fromJSON(PATH_IND_EN)

emb <- list()              # embedding matrices per construct/pole
for (con in names(CMAP)) for (pol in c("PRO", "ANTI")) {
  E <- predict(m, tok(ind[[con]][[pol]]), type = "embedding")
  E <- E[!is.na(rowSums(E)), , drop = FALSE]
  emb[[paste0(CMAP[con], ".", pol)]] <- E
}
all <- do.call(rbind, lapply(names(emb), function(k) {
  M <- emb[[k]]; rownames(M) <- paste0(k, "_", seq_len(nrow(M))); M }))
S   <- centered_cosine(all)
grp <- sub("_[0-9]+$", "", rownames(S))     # e.g. PE.PRO

# Exclude the unit diagonal in within-pole averages; include all cross-pole
# pairs. Including self-correlations would artificially inflate separation.
blockmean <- function(a, b) { ia <- grp == a; ib <- grp == b
  sub <- S[ia, ib, drop = FALSE]; if (a == b) mean(sub[upper.tri(sub)]) else mean(sub) }

cons <- c("PE", "AM", "TV")
cat("=== (i) pole contrast within construct (stance separates the poles) ===\n")
cat(sprintf("%-6s %10s %10s %10s   %s\n", "constr", "pro-pro", "anti-anti", "pro-anti", "separated?"))
for (c in cons) {
  pp <- blockmean(paste0(c, ".PRO"),  paste0(c, ".PRO"))
  aa <- blockmean(paste0(c, ".ANTI"), paste0(c, ".ANTI"))
  pa <- blockmean(paste0(c, ".PRO"),  paste0(c, ".ANTI"))
  cat(sprintf("%-6s %10.3f %10.3f %10.3f   %s\n", c, pp, aa, pa,
      ifelse(pa < pp - 0.05 & pa < aa - 0.05, "YES (pro/anti separated)", "weak")))
}
cat("\n=== (ii) pro-pro blocks between constructs vs the ordering of survey betas ===\n")
cat("(survey: beta_am 0.327 > beta_pe 0.179; PE~AM positive)\n")
for (pr in list(c("PE","TV"), c("AM","TV"), c("PE","AM"))) {
  v <- blockmean(paste0(pr[1], ".PRO"), paste0(pr[2], ".PRO"))
  cat(sprintf("  %s.PRO <-> %s.PRO : %+.3f\n", pr[1], pr[2], v))
}
cat("\n=== (iii) does pro-pro beat pro-anti between constructs? (between-construct pole contrast) ===\n")
for (pr in list(c("PE","TV"), c("AM","TV"), c("PE","AM"))) {
  pp <- blockmean(paste0(pr[1], ".PRO"), paste0(pr[2], ".PRO"))
  pa <- blockmean(paste0(pr[1], ".PRO"), paste0(pr[2], ".ANTI"))
  cat(sprintf("  %s-%s: pro-pro %+.3f  vs pro-anti %+.3f  (difference %+.3f)\n", pr[1], pr[2], pp, pa, pp - pa))
}
## ---- (iv) construct correlations two ways (manuscript Table 4) -------------
# Same PRO vocabulary, two constructions of the 3x3 construct correlation matrix:
#   (a) SEM-WE: centered-cosine S among PRO indicator embeddings -> latent
#       construct correlations from the fitted measurement model;
#   (b) M2 document centroid: per-document mean embedding, cosine to each
#       construct's PRO centroid, Pearson correlations among those doc scores.
# The contrast isolates the document-averaging step as the cause of the
# sign reversal (the vocabulary is identical).
suppressMessages(library(lavaan))
cat("\n=== (iv) construct correlations: SEM-WE latent vs M2 document centroid (Table 4) ===\n")

pro_emb <- lapply(names(CMAP), function(con) {
  E <- emb[[paste0(CMAP[con], ".PRO")]]
  rownames(E) <- paste0(CMAP[con], "_", seq_len(nrow(E))); E })
names(pro_emb) <- unname(CMAP[names(CMAP)])

S_pro <- centered_cosine(do.call(rbind, pro_emb))
meas  <- paste(sapply(names(pro_emb), function(c)
  sprintf("%s =~ %s", c, paste(rownames(pro_emb[[c]]), collapse = " + "))), collapse = "\n")
fit   <- sem(paste(meas, "TV ~ PE + AM", "PE ~~ AM", sep = "\n"),
             sample.cov = S_pro, sample.nobs = 100, std.lv = TRUE, warn = FALSE)
lv    <- lavInspect(fit, "cor.lv")

# (b) M2 document-centroid scores. Lowercase the text and remove URLs,
# @mentions, hashtag markers and non-letter characters. Join multi-word
# indicator phrases into single tokens before computing document embeddings
# and centroid scores.
suppressMessages(library(tidyverse))
df <- read_csv2(PATH_TWEETS_EN, locale = locale(encoding = "UTF-8"), show_col_types = FALSE)
txt <- df$tweet %>% str_to_lower() %>%
  str_replace_all("https?://\\S+", " ") %>% str_replace_all("@\\w+", " ") %>%
  str_replace_all("#(\\w+)", " \\1 ") %>% str_replace_all("[^\\p{L} ]", " ") %>%
  str_squish()
all_ind <- unique(unlist(lapply(ind, function(x) c(x$PRO, x$ANTI))))
for (ng in all_ind[grepl(" ", all_ind)]) txt <- str_replace_all(txt, fixed(ng), tok(ng))

vocab_emb <- as.matrix(read.word2vec(PATH_W2V_EN))
doc_emb <- t(vapply(strsplit(txt, "\\s+"), function(w) {
  w <- w[nchar(w) > 1]; w <- w[w %in% rownames(vocab_emb)]
  if (length(w) == 0) return(rep(NA_real_, ncol(vocab_emb)))
  colMeans(vocab_emb[w, , drop = FALSE])
}, numeric(ncol(vocab_emb))))
cos_to_centroid <- function(D, centroid) {
  cc <- centroid - mean(centroid); Dc <- D - rowMeans(D)
  as.numeric(Dc %*% cc) / (sqrt(rowSums(Dc^2)) * sqrt(sum(cc^2)))
}
m2_scores <- sapply(names(pro_emb), function(c) cos_to_centroid(doc_emb, colMeans(pro_emb[[c]])))
m2_cor <- cor(m2_scores, use = "pairwise.complete.obs")

cat(sprintf("%-18s %-22s %-22s\n", "construct pair", "M2 (doc centroid)", "M6 (SEM-WE latent)"))
for (pr in list(c("TV","PE"), c("TV","AM"), c("PE","AM")))
  cat(sprintf("%-18s %+21.3f %+22.3f\n", paste(pr, collapse = " with "),
              m2_cor[pr[1], pr[2]], lv[pr[1], pr[2]]))

out <- file.path(OUT_DIR, "mechanism_S_matrix.csv")
write.csv(round(S, 3), out)
cat("\nFull S matrix written to:", out, "\n")
