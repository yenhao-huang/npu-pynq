# AGENTS

NPU accelerator for the PYNQ-Z1 (Zynq-7020, `xc7z020clg400-1`). This repository
holds the hardware design, its verification, the model export path, and the
on-board runtime.

## Directory

| Path | Contents | Tracked |
| --- | --- | --- |
| `src/hw/rtl/<design>/` | synthesizable SystemVerilog | yes |
| `src/hw/tb/<design>/` | testbenches, never synthesized | yes |
| `src/hw/constraints/` | `.xdc` timing and pin constraints | yes |
| `src/hw/vivado_tcl/<design>/` | project-regenerating Tcl | yes |
| `src/test/` | Makefile, golden model, cocotb tests, vectors | yes (not `build/`, not `waves/`) |
| `src/deprecate/jit/` | deprecated self-contained just-in-time model, export, runtime and examples | yes |
| `src/common/` | the ATen op vocabulary (`ops.py`: op kinds and argument reading) that export and vendors share; imports no other `src/` package | yes |
| `src/vendors/<vendor>/` | what one accelerator needs at run time: `spec/` (hardware facts) and `driver/` (board side); read by export and runtime, references neither | yes |
| `src/export/` | host-side model export: PyTorch front end (load, torch.export, FX-pass quantization, torch-mlir import), the C++ middle end `pynqo-middle-end`, the C++ back end `pynqo-backend`, and each device's compile-time code in its delegate, `backend/delegates/<device>/` | yes |
| `src/export/backend/delegates/<device>/` | one device's compile-time code (C++): claim rule (`allow_op.h`, header-only), entry point (`compile.cpp`), `spec/`, `mlir/`, `codegen/`, `package/`; `pynqo-middle-end` includes only `allow_op.h`, `pynqo-backend` links the rest | yes |
| `src/deploy/` | board bundles and sealed release archives | yes |
| `src/runtime/` | on-board overlay loading and execution | yes |
| `examples/` | demos built on export and runtime | yes |
| `tools/ic/` | agent-facing lint/sim/debug/view/synth toolchain | yes |
| `.pi/`, `.mcp.json` | attach those tools to pi and to MCP clients | yes |
| `docs/` | specifications and repository rules | yes |
| `docs/human/` | human-confirmed features, roadmap, and weekly changelog | yes |
| `.codex/skills/dev/` | shared development workflow skills | yes |
| `.codex/skills/deploy/` | setup and deployment skills | yes |
| `.codex/skills/custom/ic_design/` | repository-specific IC design skills | yes |
| `openspec/` | change proposals and specifications | yes |
| `dist/` | deploy staging, mirrored to the board | no, empty by design |
| `.ic/` | run store written by `tools/ic` | no, machine-local |
| `vivado_projects/`, `results/` | Vivado output | no |

[docs/rules/index.md](docs/rules/index.md) is the repository-wide rule index;
[docs/rules/filetree.md](docs/rules/filetree.md) is the authority on the tree
and on what may not be added.

## Rules

- planning document default at C:/Users/User/Desktop/agent_workspace/npu/npu_repo_in_pynq
- Load the PYNQ password from the `PYNQ_PASSWORD` environment variable in the `.env` file.
- Write in English: documentation, code comments and docstrings, commit
  messages, and issue and pull-request bodies. Quoted tool output, log
  excerpts, error strings, and a person's own words are reproduced verbatim in
  whatever language they were written. Convert an existing non-English document
  when it is next substantially revised, not in a separate pass.
- Never commit a Vivado project directory or a bitstream. Regenerate the
  project with
  `vivado -mode batch -source src/hw/vivado_tcl/<design>/build_overlay.tcl`,
  and attach bitstreams to a GitHub Release.
- `src/test/model/` defines the numeric contract that `src/hw/` implements and
  `src/deprecate/jit/export/` must match: quantization, rounding, saturation, accumulator
  width and overflow. Change it only deliberately; both sides depend on it.
- Dependencies point one way. `examples/` may import from `src/`; nothing under
  `src/` may import from `examples/`.
- Before creating or updating anything under `examples/`, read
  [docs/rules/filetree.md](docs/rules/filetree.md) and
  [docs/rules/create-example.md](docs/rules/create-example.md), and follow
  their requirements.
  Example guides are Linux only (Windows through WSL); keep them consistent
  with the change.
- `dist/` holds build products staged for the board. Nothing is authored
  there; it is empty in a clean checkout.
- Every RTL change needs a corresponding testbench change, or a note in the
  commit explaining why coverage is unchanged.
- Run `make -C src/test lint sim` before pushing. CI runs the same two targets.
- The tools under `tools/ic/` give second-scale RTL feedback: `ic lint` after
  every edit, `ic sim` for a verdict plus a waveform handle, and
  `ic first_mismatch` to locate a divergence without opening the waveform.
  Run `ic doctor` to see what is installed. Never read a `.fst`, `.vcd` or
  `sim.log` directly; use the handle tools. See
  [docs/goals/0924-ic-design-tools/README.md](docs/goals/0924-ic-design-tools/README.md), and
  [docs/goals/0924-ic-design-tools/acceptance/reproduce.md](docs/goals/0924-ic-design-tools/acceptance/reproduce.md) to reproduce
  each tool.
- Adding a tool backend touches one file under `tools/ic/ic_core/tools/`, and a
  new category one folder. The daemon, CLI, MCP server and pi extension are
  generated from the registry and must not be edited to add a tool.
- Synthesis is self-hosted only. Do not add Vivado steps to `ci.yml`; GitHub
  hosted runners cannot run Vivado.
- Work from one claimed issue in a dedicated worktree on branch
  `npu/issue<issue-id>-<agent-id>` cut from `dev`, and merge it back into `dev`
  through a pull request. Never commit directly to `main` or `dev`.
- Never merge `dev` into `main`. `main` is the deploy version and that merge is
  a person's decision; prepare it and report what you could not verify.
- Every approved `dev` → `main` deployment merge must be followed by a GitHub
  Release. Releases are semantic-version tags on `main`, using the default
  patch sequence `v0.1.0` → `v0.1.1` → `v0.1.2` unless a release decision
  explicitly selects a new major or minor version. The promotion declares that
  version as `changelog/vMAJOR.MINOR.PATCH.md`. Cut `release/vMAJOR.MINOR.PATCH`
  from `dev` first: pushing it runs the `release` workflow, and a passing run
  leaves a draft Release holding the packages and the board evidence. Only then
  prepare the promotion pull request, and merge it with a merge commit.
  Publishing is the `publish` workflow, never a hand-published Release. The
  `release-npu-pynq` skill under `.codex/skills/deploy/` has the full procedure.
- When you prepare a `dev` → `main` merge, remind the person to check the
  figures in `README.md`. If the software stack (export, runtime, or driver)
  changed, the Software Stack figure (`docs/assets/npu-compilation-stack.svg`)
  may need a change. If the hardware (`src/hw/`) changed, the Hardware
  Architecture figure (`docs/assets/npu-hardware-architecture.svg`) may need a
  change. Do not redraw the figures yourself.
- Agents may read `docs/human/`, but must obtain explicit human confirmation
  for the exact batch before creating, editing, appending, formatting,
  renaming, moving, or deleting anything under it. Code, issue, PR, merge, and
  release approval do not imply approval to update human documents.

Full Git rules:
[docs/rules/git/](docs/rules/git/) — branches, commits, pull requests, issues.

## GitHub authentication on Windows

- The regular Windows `User` account has the persistent `gh` login. Codex's
  `CodexSandboxOffline` account may report an invalid token after a restart.
- If `gh auth status` fails in the sandbox, check it again with approved host-user
  command execution and use that context for authorized GitHub operations.
  Do not repeatedly log in inside the sandbox or expose tokens in chat.

## Commands

```bash
make -C src/test lint     # TOP=<module> to pin the lint root
make -C src/test sim      # runs every src/hw/tb/*/tb_*.sv it finds
make -C src/test clean
```

```bash
vivado -mode batch -source src/hw/vivado_tcl/<design>/build_overlay.tcl
```

## Board

PYNQ-Z1 at `192.168.2.99`, user `xilinx`, over direct Ethernet. Transfers use
the `send-to-pynq-board` skill under `.codex/skills/deploy/`. Credentials are
never stored in this repository.
