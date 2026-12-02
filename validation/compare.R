readings <- read.csv(file("stdin"), colClasses = "character")
a <- as.numeric(readings$a)
b <- as.numeric(readings$b)
stopifnot(
  requireNamespace("truncnorm", quietly = TRUE),
  as.character(packageVersion("truncnorm")) == "1.0.9",
  all(is.finite(a)), all(is.finite(b)), all(a < b)
)
cat(sprintf("R %s; truncnorm %s\n", getRversion(), packageVersion("truncnorm")), file = stderr())

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0L) {
  means <- truncnorm::etruncnorm(a, b)
  variances <- truncnorm::vtruncnorm(a, b)
  cat("mean,variance\n")
  cat(sprintf("%a,%a", means, variances), sep = "\n")
} else if (args[[1L]] == "--benchmark") {
  repeats <- as.integer(args[[2L]])
  iterations <- as.integer(args[[3L]])
  benchmark <- function(a, b) {
    call <- function() {
      truncnorm::etruncnorm(a, b)
      truncnorm::vtruncnorm(a, b)
    }
    for (index in seq_len(100L)) call()
    replicate(repeats, {
      start <- Sys.time()
      for (index in seq_len(iterations)) call()
      (as.numeric(difftime(Sys.time(), start, units = "secs")) * 1e9) / iterations
    })
  }
  scalar <- benchmark(a[[1L]], b[[1L]])
  batch <- benchmark(a, b)
  cat("scalar_ns,batch_ns\n")
  cat(sprintf("%.17g,%.17g", scalar, batch), sep = "\n")
} else {
  stop("Unrecognized comparison mode")
}
