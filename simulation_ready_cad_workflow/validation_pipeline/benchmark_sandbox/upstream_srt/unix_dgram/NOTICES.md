# Source and license notices

- The patch applies to Anthropic `sandbox-runtime`, pinned by
  `source-pins.json`. The upstream project is distributed under Apache-2.0;
  preserve its license and notices with upstream sources or built distributions.
- The libseccomp v2.5.1 header inputs retain their upstream LGPL-2.1 notices.
  They are supplied by the builder's caller and are not vendored here.
- GCC, the linker and static libc are external toolchain dependencies. This
  source directory does not include them or grant additional rights to their
  binaries.
- The patch, builder and offline verifier are the repository's own adapter
  work. This notice does not relicense the repository or upstream dependencies.

The offline verifier was retained from the original reviewed source recipe.
The local builder replaces that recipe's environment-specific SSH/deployment
driver; it does not import or execute any old deployment helper.
