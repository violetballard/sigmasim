# FCI in pcalg on the exact oracle answers exported by sigmasim.reference.
# Usage: Rscript run_pcalg.R worlds.json pcalg_out.json
# Needs pcalg and jsonlite. Marks: amat[a, b] is the mark at b (1 circle, 2 arrowhead, 3 tail).
suppressMessages({library(pcalg); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
W <- fromJSON(args[1], simplifyVector = FALSE)
out <- lapply(W, function(w) {
  p <- w$p
  e <- list2env(w$t)
  it <- function(x, y, S, suffStat) {
    a <- min(x, y) - 1; b <- max(x, y) - 1; S <- sort(S) - 1
    get(paste0(a, ",", b, "|", paste(S, collapse = ",")), envir = e)
  }
  run <- function(sel) {
    m <- fci(list(), it, alpha = 0.5, labels = as.character(seq_len(p)),
             selectionBias = sel, rules = rep(TRUE, 10))@amat
    dimnames(m) <- NULL
    m
  }
  list(tag = w$tag, with_selection = run(TRUE), without_selection = run(FALSE))
})
write_json(out, args[2], digits = NA)
cat("done:", length(out), "graphs\n")
