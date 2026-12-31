# FCI and FCI-JCI in pcalg on correlation matrices exported from simulated data.
# Usage: Rscript run_pcalg_jci.R jci_worlds.json jci_pcalg_out.json
# pcalg's JCI does not support selection bias, so FCI-JCI runs with selectionBias = FALSE.
suppressMessages({library(pcalg); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
W <- fromJSON(args[1], simplifyVector = FALSE)
out <- lapply(W, function(w) {
  C <- do.call(rbind, lapply(w$C, unlist)); p <- ncol(C)
  ss <- list(C = C, n = w$n)
  ctx <- unlist(w$contexts)
  lab <- as.character(seq_len(p))
  strip <- function(m) { m <- m@amat; dimnames(m) <- NULL; m }
  list(tag = w$tag,
       fci_sel = strip(fci(ss, gaussCItest, alpha = 0.01, labels = lab, selectionBias = TRUE)),
       fci_nosel = strip(fci(ss, gaussCItest, alpha = 0.01, labels = lab, selectionBias = FALSE)),
       jci123 = strip(fci(ss, gaussCItest, alpha = 0.01, labels = lab, selectionBias = FALSE, jci = "123", contextVars = ctx)))
})
write_json(out, args[2], digits = NA)
