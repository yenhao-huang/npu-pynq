# SmolLM2 on PYNQ-Z1

Export SmolLM2-135M-Instruct on your computer, then chat with it on the board.
The NPU handles the matrix multiplications, the ARM CPU does the rest.

We last ran this on the board on 2026-11-01: the output matched the host
simulator. Don't expect speed: prefill takes about 48 s and decode about
0.5 tokens/s.

## Before you start

You need Linux. On Windows, run `wsl --install -d Ubuntu` in PowerShell, open
Ubuntu, and clone the repository there (under `~`, not `/mnt/c`, or the first
build crawls).

Install the tools, from the repository root:

```bash
sudo apt install -y python3-venv build-essential cmake ninja-build wget
wget -O /tmp/npu-llvm.sh https://apt.llvm.org/llvm.sh
sudo bash /tmp/npu-llvm.sh 22
sudo apt install -y llvm-22-dev clang-22 lld-22 mlir-22-tools libmlir-22-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/export/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

## Export

```bash
curl --fail --location --retry 3 --create-dirs \
  --output "examples/smollm-safetensors/model/checkpoint/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/{config.json,tokenizer.json,tokenizer_config.json,model.safetensors}"
bash examples/smollm-safetensors/download_calib.sh   # C4 calibration text -> data/calib/smollm.txt
python -m src.export.cli build examples/smollm-safetensors/configs/export_riscv_npu_without_att.yml --out dist/smollm/package
```

The export measures each layer's INT8 activation scale on that text
(`calibration:` in the configs): the first 200 documents of a pinned C4 shard
(English validation, ODC-BY), checked by size and SHA-256. It is never committed.

The first time, this builds the compiler tools: go get a coffee, it takes
about 15 minutes and 4 GB of memory. After that an export takes about five.

The configs live in `configs/`:

| Config | NPU driven by |
| --- | --- |
| `export_riscv_npu_without_att.yml` | RV32IMC programs on the CVA6 scalar core for the linear layers only (the default); `allow_ops` keeps the attentions in float on the CPU. Needs a bitstream built with `--scalar-impl CVA6`. Exported on the host and run on the board: decode 1.37 s/token. |
| `export_risc_v_npu.yml` | as the default, but the attentions also run on the matrix core; needs the same bitstream. Not yet exported or run on the board. |
| `export_w8a8_dynamic.yml` | as the default, but quantized with `w8a8_dynamic`: each linear layer's input scale is computed per token at run time, so no calibration text is needed. Measured on the host with attention quantized too (#244), `w8a8_dynamic`'s WikiText-2 perplexity is 31.6, against 60.3 for `w8a8` and 29.9 in float. Needs the same bitstream. Exported on the host and run on the board: decode 1.38 s/token, 0.5 % slower than `w8a8`. |
| `export.yml` | the fixed `npu_pynq` instruction stream, which runs on the board with the default bitstream |

To use the `npu_pynq` one, swap the config in the command above and build the
bitstream without `--scalar-impl CVA6`.

**(Optional) Try it on your computer.** `--backend host` runs everything on
this CPU, the NPU's matrix multiplications included, so it checks the model
but not the NPU program:

```bash
python -m src.runtime.cli llm dist/smollm/package --backend host \
  --chat --stream --prompt "What is the capital of France?" --max-new 100
```

## Build the NPU bitstream (recommended on Windows)

The export targets a 16 x 16 NPU, so the bitstream must be one too. Build it
on Windows, where Vivado is installed; PowerShell from the repository root
works. It refuses to run while `src/` has uncommitted changes.

```powershell
vivado -mode batch -source src/hw/vivado_tcl/npu_accelerator/build_overlay.tcl -tclargs --scalar-impl CVA6 --allow-dirty
```

The CVA6 build is exploratory. `--allow-dirty` skips the overlay verifier and
publishes nothing, so `--out` has no effect: the script stops after routing
and leaves the BIT and HWH in its project,
`build/vivado/npu_accelerator_16x16_cva6/project/`. Copy them into the
directory the deploy step sends:

```powershell
$proj = "build/vivado/npu_accelerator_16x16_cva6/project"
New-Item -ItemType Directory -Force dist/smollm/overlay | Out-Null
Copy-Item "$proj/npu_accelerator.runs/impl_1/npu_accelerator_bd_wrapper.bit" dist/smollm/overlay/npu_accelerator.bit
Copy-Item "$proj/npu_accelerator.gen/sources_1/bd/npu_accelerator_bd/hw_handoff/npu_accelerator_bd.hwh" dist/smollm/overlay/npu_accelerator.hwh
```

For the `npu_pynq` config, drop both flags and add `--out dist/smollm/overlay`:
that build is verified, and the script copies the overlay there itself.

Already have a 16 x 16 `npu_accelerator.bit` and `npu_accelerator.hwh`? Skip Vivado and
put them in `dist/smollm/overlay/`. Cloned the repository inside WSL? Copy
the two files from Windows into WSL's `dist/smollm/overlay/`.

## Run on the board

```bash
bash src/deploy/deploy.sh dist/smollm examples/smollm-safetensors/smollm_safetensors.ipynb
ssh -t xilinx@192.168.2.99 'cd ~/jupyter_notebooks/smollm && sudo env XILINX_XRT=/usr \
  /usr/local/share/pynq-venv/bin/python3 -m src.runtime.cli llm package --overlay overlay/npu_accelerator.bit \
  --chat --stream --prompt "What is the capital of France?" --max-new 32'
# or open http://192.168.2.99:9090/notebooks/smollm/smollm_safetensors.ipynb (root PYNQ kernel)
```
