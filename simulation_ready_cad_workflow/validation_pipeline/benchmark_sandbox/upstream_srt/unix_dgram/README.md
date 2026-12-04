# Private Unix datagram filter source

This is the source recipe for the SRT 0.0.77 `apply-seccomp` executable used by
the accepted adapter. It contains no executable, installed runtime, credential,
remote deployment helper, or downloaded upstream checkout.

`unix-dgram-candidate.patch` changes only the upstream filter generator. It allows
AF_UNIX SOCK_DGRAM with the existing 32-bit domain and low-four-bit type masks.
Other Unix socket types and the complete io_uring denial remain unchanged.
The upstream `apply-seccomp.c` wrapper is unchanged. Namespace, filesystem,
network and mandatory tool-policy boundaries remain separate requirements.

## Required existing inputs

Supply an existing sandbox-runtime checkout at commit
`6fa731368807419ee157f9a3fac955fefe1019c6` and libseccomp v2.5.1 source.
`source-pins.json` records the exact source URLs and digests. The builder verifies
the two C sources and two libseccomp header inputs before creating its output.
It expands only the libseccomp header version placeholders to `2/5/1`.
Nothing is downloaded or installed by this directory.

The recorded Linux build used GCC 9.4.0
(`Ubuntu 9.4.0-1ubuntu1~20.04.1`), libseccomp2 `2.5.1-1ubuntu1~20.04.2`,
and the existing static libc/linker inputs. Their full toolchain was not captured
as a reproducible image. The recorded compiler/library hashes are provenance,
not a promise that a different machine produces identical ELF bytes.

```sh
python3 simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/upstream_srt/unix_dgram/build.py \
  --sandbox-runtime-source /existing/sandbox-runtime \
  --libseccomp-source /existing/libseccomp-2.5.1 \
  --libseccomp-library /usr/lib/x86_64-linux-gnu/libseccomp.so.2 \
  --cc /usr/bin/x86_64-linux-gnu-gcc-9 \
  --strip /usr/bin/strip --patch /usr/bin/patch \
  --output /fresh/build-directory
```

The output must be new and outside the supplied source trees and this directory.
The commands preserve the measured recipe: compile/export both baseline and
patched BPF for x86-64 and aarch64; compare their decisions as data; generate the
architecture-selected C header; compile the unchanged wrapper with
`-static -O2 -Wall -Wextra`; then strip it. Only the filter generators execute.
Neither wrapper nor a kernel filter is executed by the builder.

The recorded x86-64 candidate digest is
`9360f130079358efc93086308a221ceb47a0346710fe605f416335041943f36e`.
Different BPF or wrapper digests are retained as unaccepted build results; no
profile digest is changed automatically. The builder writes its commands,
outputs and status to `build-receipt.json`. It has not been used to rebuild a
runtime during this source-publication pass; the recorded binary came from the
earlier verified recipe.

## Deployment boundary

There is deliberately no automatic installer. In a separately owned clone of
the pinned, patched SRT package, the corresponding target is
`node_modules/@anthropic-ai/sandbox-runtime/vendor/seccomp/x64/apply-seccomp`.
Do not replace a shared runtime while a run is active. Configure the exact
entrypoint and reviewed wrapper digest in the normal runtime profile.

A matching binary digest does **not** certify a new machine. The existing
adapter preflight and source-pin checks must still pass before account/input
release. Do not enable `allowAllUnixSockets`, weaker nesting (outside the
`shared-proc` installation of `bench setup`, see ../../UPSTREAMS.md), or bypass those
checks. `verify_predicate.py` is an offline BPF interpreter; its successful
comparison alone does not prove kernel isolation or native client compatibility.

See [NOTICES.md](NOTICES.md) for source attribution and dependency licenses.
