#!/usr/bin/env Rscript
# Paper guide: Study 1; Table 1 sensitivity
# Purpose: Compare sample-size effects in a simpler one-factor model without residual covariances.
# Inputs / outputs: Bundled synthetic caches -> console CFI, RMSEA and SRMR.

# Sensitivity analysis: fit each Study 1 pool without residual covariances
# at N = 8400 (document count) and N_eff = 2400, and compare CFI/RMSEA.
# Table 1 uses N_eff = 2400; its residual-covariance models are in table1_neff_full.R.
suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))
m   <- read.word2vec(PATH_W2V_EN)
ind <- fromJSON(PATH_IND_EN)
tok <- function(p) gsub(" ", "X", p)
cc  <- function(E){z<-t(scale(t(E),TRUE,FALSE));z<-z/sqrt(rowSums(z^2));tcrossprod(z)}

pools <- list(
  "TV PRO"=ind$trust_vaccines$PRO, "TV ANTI"=ind$trust_vaccines$ANTI,
  "PE PRO"=ind$pro_env$PRO,        "PE ANTI"=ind$pro_env$ANTI,
  "AM PRO"=ind$accept_mig$PRO,     "AM ANTI"=ind$accept_mig$ANTI)

fitpool <- function(phrases, nobs){
  E <- predict(m, tok(phrases), type="embedding"); E <- E[!is.na(rowSums(E)),,drop=FALSE]
  v <- paste0("i", seq_len(nrow(E))); rownames(E) <- v
  S <- cc(E)
  f <- tryCatch(cfa(paste0("F =~ ", paste(v, collapse=" + ")),
                    sample.cov=S, sample.nobs=nobs, estimator="ML", std.lv=TRUE),
                error=function(e) NULL)
  if (is.null(f)) return(c(NA,NA,NA))
  fitMeasures(f, c("cfi","rmsea","srmr"))
}

cat(sprintf("%-8s | %-22s | %-22s\n","pool","N=8400 (doc count)","N_eff=2400"))
cat(sprintf("%-8s | %6s %6s %6s | %6s %6s %6s\n","","CFI","RMSEA","SRMR","CFI","RMSEA","SRMR"))
for (nm in names(pools)){
  a <- fitpool(pools[[nm]], 8400); b <- fitpool(pools[[nm]], 2400)
  cat(sprintf("%-8s | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f\n",
              nm, a["cfi"],a["rmsea"],a["srmr"], b["cfi"],b["rmsea"],b["srmr"]))
}
cat("\nNote: SRMR is identical across N (does not use sample.nobs).\n")
