#!/usr/bin/env Rscript
# Paper guide: Study 2b; Table 6; Appendix C.3
# Purpose: Retrain 40 times in each of 12 size/dimension cells and back-solve effective N.
# Inputs / outputs: Synthetic tokenized corpus -> output/sim2b_extended_results.csv.

# Study 2b effective-N calibration on a grid of corpus sizes and embedding
# dimensions. For each cell we
# retrain the pipeline 40 times, take the empirical SD of the standardized betas,
# and back-solve N_eff = N_REF * (mean analytic SE / empirical SD)^2.
suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
set.seed(20260621)
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))
corpus <- readLines(PATH_CORPUS_EN, warn = FALSE)
ind <- fromJSON(PATH_IND_EN)
CM <- c(pro_env="PE", accept_mig="AM", trust_vaccines="TV"); tk <- function(p) gsub(" ","X",p)
cc <- function(E){z<-t(scale(t(E),TRUE,FALSE));z<-z/sqrt(rowSums(z^2));tcrossprod(z)}
N_REF <- 1000; REPS <- 40; SIZES <- c(1000,2000,4000,8400); DIMS <- c(50,100,300)

one <- function(lines, d){
  m <- word2vec(x=lines, type="skip-gram", dim=d, window=5, iter=20, min_count=1, threads=1L)
  V <- nrow(as.matrix(m))                       # vocabulary size
  vars<-list(); rows<-list()
  for (con in names(CM)){ E<-predict(m, tk(ind[[con]]$PRO), type="embedding"); E<-E[!is.na(rowSums(E)),,drop=FALSE]
    if (nrow(E)<3) return(NULL); nm<-paste0(CM[con],"_",seq_len(nrow(E))); rownames(E)<-nm; vars[[CM[con]]]<-nm; rows[[con]]<-E }
  S<-cc(do.call(rbind,rows))
  meas<-paste(sapply(names(vars),\(c)sprintf("%s =~ %s",c,paste(vars[[c]],collapse=" + "))),collapse="\n")
  mod<-paste(meas,"TV ~ PE + AM","PE ~~ AM",sep="\n")
  f<-tryCatch(sem(mod,sample.cov=S,sample.nobs=N_REF,std.lv=TRUE,warn=FALSE),error=function(e)NULL)
  if(is.null(f)||!lavInspect(f,"converged")) return(NULL)
  b<-standardizedSolution(f); b<-b[b$op=="~",]
  list(V=V, bpe=b$est.std[b$rhs=="PE"], bam=b$est.std[b$rhs=="AM"],
       spe=b$se[b$rhs=="PE"], sam=b$se[b$rhs=="AM"])
}

rows<-list()
for (n in SIZES) for (d in DIMS){
  cat(sprintf("[2b] n=%d d=%d ...\n", n, d)); flush.console()
  bpe<-bam<-spe<-sam<-Vv<-numeric(0); ok<-0
  for (r in 1:REPS){
    idx <- if(n>=length(corpus)) seq_along(corpus) else sample(length(corpus),n)
    res <- tryCatch(one(corpus[idx],d), error=function(e)NULL)
    if (is.null(res)) next
    ok<-ok+1; bpe<-c(bpe,res$bpe); bam<-c(bam,res$bam); spe<-c(spe,res$spe); sam<-c(sam,res$sam); Vv<-c(Vv,res$V)
  }

  sd_pe<-sd(bpe); sd_am<-sd(bam)
  neff_pe <- N_REF*(mean(spe)/sd_pe)^2; neff_am <- N_REF*(mean(sam)/sd_am)^2
  rows[[length(rows)+1]] <- data.frame(n_docs=n, d=d, reps=ok, V=round(mean(Vv)),
    sd_pe=round(sd_pe,3), sd_am=round(sd_am,3),
    Neff_pe=round(neff_pe), Neff_am=round(neff_am))
  cat(sprintf("    reps_ok=%d  SD_pe=%.3f SD_am=%.3f  Neff_pe=%d Neff_am=%d\n",
    ok, sd_pe, sd_am, round(neff_pe), round(neff_am)))
}
res<-do.call(rbind,rows); write.csv(res,file.path(OUT_DIR, "sim2b_extended_results.csv"),row.names=FALSE)
cat("\n=== Study 2b extended (40 reps/cell) ===\n"); print(res,row.names=FALSE); cat("\nDONE\n")
