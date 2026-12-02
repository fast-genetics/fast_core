# The originals against which the answer keys of fast_core were made, pinned: R 4.3.3 of
# Ubuntu 24.04 with the reference BLAS and LAPACK (no OpenBLAS in the image), the R package
# psych (for psych::r.test), and PLINK 1.9 v1.90b7.2. Taken from mr_fast's
# container/originals/Dockerfile (commit 15666e7) without the packages only mr_fast needs.
# Not built yet (no Docker daemon where it was written), like the file it was taken from.
#   docker build -t fast_core-original container/original
#   docker run --rm -v "$PWD":/w -w /w/crates/rstats/tests/fixtures fast_core-original Rscript linalg_gen.R
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      r-base-core r-base-dev r-cran-psych plink1.9 build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
CMD ["R"]
