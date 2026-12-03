# The originals against which the answer keys of fast_core were made, pinned: R 4.3.3 of
# Ubuntu 24.04 with the reference BLAS and LAPACK (no OpenBLAS in the image), the R package
# psych (for psych::r.test), PLINK 1.9 v1.90b7.2, data.table 1.14.10 and 1.18.6.1, and htslib
# 1.19's tabix. Taken from mr_fast's container/originals/Dockerfile (commit 15666e7) without
# the packages only mr_fast needs. Not built as an image yet (no Docker daemon where it was
# written); the keys of v0.3.0 were made on an Ubuntu 24.04 machine with these packages
# installed the same way.
#   docker build -t fast_core-original container/original
#   docker run --rm -v "$PWD":/w -w /w/crates/rstats/tests/fixtures fast_core-original Rscript linalg_gen.R
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      r-base-core r-base-dev r-cran-psych r-cran-data.table plink1.9 tabix python3 build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
# data.table 1.18.6.1 beside Ubuntu's 1.14.10, for the key of fast_base::fread (DT18_LIB)
RUN mkdir -p /opt/dt18 \
    && (curl -fsSL -o /tmp/dt.tar.gz https://cran.r-project.org/src/contrib/data.table_1.18.6.1.tar.gz \
        || curl -fsSL -o /tmp/dt.tar.gz https://cran.r-project.org/src/contrib/Archive/data.table/data.table_1.18.6.1.tar.gz) \
    && R CMD INSTALL --library=/opt/dt18 /tmp/dt.tar.gz && rm /tmp/dt.tar.gz
ENV DT18_LIB=/opt/dt18
CMD ["R"]

# The Python originals (fast_numpy, fast_scipy, fast_pandas) are pinned as a conda-forge
# environment, not as Ubuntu packages:
#   micromamba create -p /opt/ref -c conda-forge python=3.13 numpy=2.4.3 pandas=2.3.3 scipy=1.15.0 \
#       "libblas=*=*netlib" "liblapack=*=*netlib" "libcblas=*=*netlib"
# and run with NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR".
