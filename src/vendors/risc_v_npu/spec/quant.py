"""The quantization schemes the NPU accepts.

The array multiplies INT8 by INT8 into INT32. The schemes themselves are defined
by the export's quantization front end; this names the ones the NPU can run,
and the export refuses any other when the package targets the NPU.

Copied from src/vendors/npu_pynq/spec/quant.py: the CVA6 build has the same
matrix core, so it accepts the same schemes (plan 2026-1112-003 section 6.2).
"""

ACCEPTED_SCHEMES = ('w8a8', 'w8a8_dynamic', 'w4a8')

# The op kinds (src/common/ops.py KINDS) whose GEMMs the array runs once
# quantized. The export quantizes them, and a config's allow_ops picks among
# them; a kind left in float is one the middle end's claim rule
# (backend/delegates/<device>/allow_op.h) does not take, so it runs on the CPU.
OPS = ('linear', 'conv2d', 'attention')
