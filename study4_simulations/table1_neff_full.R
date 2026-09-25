#!/usr/bin/env Rscript
# Paper guide: Study 1; Table 1
# Purpose: Refit each fixed pool with up to two residual covariances at N=2400 and N=8400.
# Inputs / outputs: Bundled synthetic embedding + indicator JSON -> console fit table.

suppressMessages({library(word2vec); library(lavaan); library(jsonlite)})
ROOT <- Sys.getenv("SEMWE_ROOT", unset = getwd())
source(file.path(ROOT, "config.R"))
JOINER <- "X"; MAX_RES_CORS <- 2; SEM_COS_THRESHOLD <- 0.30
m   <- read.word2vec(PATH_W2V_EN)
ind <- fromJSON(PATH_IND_EN)
tok <- function(p) gsub(" ", JOINER, p)
centered_cosine <- function(emb){z<-t(scale(t(emb),TRUE,FALSE));z<-z/sqrt(rowSums(z^2));tcrossprod(z)}

detect_morph_pairs <- function(tokens, model){
  raw <- tolower(gsub(JOINER," ",tokens)); wl <- lapply(raw,function(s)strsplit(s," ")[[1]])
  mp <- list(); sc <- list(); if(length(tokens)<2) return(list())
  emb <- predict(model,tokens,type="embedding"); cm <- NULL
  if(!any(is.na(rowSums(emb)))){nr<-sqrt(rowSums(emb^2));nr[nr==0]<-1;en<-emb/nr;cm<-en%*%t(en)}
  for(i in 1:(length(tokens)-1)) for(j in (i+1):length(tokens)){
    morph<-FALSE
    for(wa in wl[[i]]) {for(wb in wl[[j]]){ml<-min(nchar(wa),nchar(wb)); if(ml<6) next
      k<-0; while(k<ml && substr(wa,k+1,k+1)==substr(wb,k+1,k+1)) k<-k+1
      if(k>=6){morph<-TRUE;break}}; if(morph) break}
    if(morph) mp[[length(mp)+1]]<-c(i,j)
    else if(!is.null(cm)&&!is.na(cm[i,j])&&cm[i,j]>SEM_COS_THRESHOLD)
      sc[[length(sc)+1]]<-list(pair=c(i,j),cos=cm[i,j])
  }
  if(length(mp)>MAX_RES_CORS){if(!is.null(cm)){mc<-sapply(mp,function(p)cm[p[1],p[2]]);mp<-mp[order(-mc)][1:MAX_RES_CORS]}else mp<-mp[1:MAX_RES_CORS]}
  rem<-MAX_RES_CORS-length(mp); sp<-list()
  if(rem>0&&length(sc)>0){ss<-sc[order(sapply(sc,function(x)-x$cos))];tk<-min(rem,length(ss));sp<-lapply(ss[1:tk],function(x)x$pair)}
  c(mp,sp)
}

fit_pool <- function(phrases, nobs){
  toks <- tok(phrases)
  E <- predict(m, toks, type="embedding"); keep<-!is.na(rowSums(E)); E<-E[keep,,drop=FALSE]; toks<-toks[keep]
  v <- paste0("i",seq_len(nrow(E))); rownames(E)<-v; S<-centered_cosine(E)
  pairs <- detect_morph_pairs(toks, m)
  meas <- paste0("F =~ ", paste(v, collapse=" + "))
  if(length(pairs)>0){cs<-paste(sapply(pairs,function(p)sprintf("%s ~~ %s",v[p[1]],v[p[2]])),collapse="\n"); meas<-paste(meas,cs,sep="\n")}
  f <- tryCatch(cfa(meas, sample.cov=S, sample.nobs=nobs, estimator="ML", std.lv=TRUE), error=function(e)NULL)
  if(is.null(f)) return(c(NA,NA,NA,length(pairs)))
  fm<-fitMeasures(f,c("cfi","rmsea","srmr")); c(fm["cfi"],fm["rmsea"],fm["srmr"],length(pairs))
}

pools <- list("TV PRO"=ind$trust_vaccines$PRO,"TV ANTI"=ind$trust_vaccines$ANTI,
  "PE PRO"=ind$pro_env$PRO,"PE ANTI"=ind$pro_env$ANTI,
  "AM PRO"=ind$accept_mig$PRO,"AM ANTI"=ind$accept_mig$ANTI)
cat(sprintf("%-8s | %-21s | %-21s | corr\n","pool","N_eff=2400","N=8400"))
cat(sprintf("%-8s | %6s %6s %6s | %6s %6s %6s |\n","","CFI","RMSEA","SRMR","CFI","RMSEA","SRMR"))
for(nm in names(pools)){
  b<-fit_pool(pools[[nm]],2400); a<-fit_pool(pools[[nm]],8400)
  cat(sprintf("%-8s | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f | %d\n",
    nm,b[1],b[2],b[3],a[1],a[2],a[3],a[4]))
}
