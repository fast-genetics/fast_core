# fast_core

The shared foundations of the [fast-genetics](https://github.com/fast-genetics) tools: the
parts of R's runtime that the originals' results rest on, reproduced bit for bit (random
numbers, distribution functions, statistics, linear algebra in R's order), 80-bit arithmetic
without x86-only code, readers for PLINK panels and tabix-indexed tables, and the harness
that compares a port with its answer key.

**State: empty.** What goes here, in which order, and how each tool moves onto it is in
[fast-genetics/skills, issue 19](https://github.com/fast-genetics/skills/issues/19).

This is a library for the tools of the organisation, not a tool to run.

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).
