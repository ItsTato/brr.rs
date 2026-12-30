import Init.Omega

/-!
# Roofline impossibility proof for brr.rs

This file records, in Lean 4, the arithmetic behind the hardware roofline
for exact LFM3-VL-2B Q4_K_M inference on the target laptop.

Inputs (all conservative upper bounds / lower bounds, chosen to favor the
hypothetical "10x" claim):

* Resident weights after the engine's Q4_K head requantization:
    1,091,380,480 total tensor bytes
  - (215,040,000 original Q6_K head - 147,456,000 Q4_K head)
  = 1,023,796,480 bytes.
  Every decoded token must stream these dense weights from DRAM: the working
  set (about 1 GiB) is far larger than the 6 MiB L3 cache, so no cache reuse
  across tokens is possible.

* Generous DRAM ceiling: dual-channel DDR4-2666 theoretical peak
    2 channels * 8 bytes * 2 (DDR) * 1.333e9 transfers/s
  = 42,656,000,000 bytes/s.
  This is ~2.2x higher than the 17-19 GB/s this machine actually sustains,
  and uses the theoretical bus peak rather than a measured number.

* FLOPs per prompt/prefill token (from `notes/perf_baseline.md`, 24-layer
  LFM3 backbone incl. head/FFN/shortconv/attention projections):
    3,457,000,000 FLOPs/token.

* Absolute AVX2 issue upper bound for any exact int8/4-bit kernel on this
  CPU (4 cores, no AVX-512/VNNI, generous 4.4 GHz all-core turbo, 3 vector
  ALU instructions/cycle/core, and 32 useful FLOPs per vector instruction
  after accounting for the required byte-multiply + pair-reduce pair):
    4 * 4,400,000,000 * 3 * 32 = 1,689,600,000,000 FLOP/s.
  Real sustained clocks and ports are lower; the current kernel reaches about
  280 GFLOP/s on the isolated matmul microbenchmark.

The theorems below use only arithmetic on these constants, so `by decide`
closes them without trusting external automation.
-/

namespace BrrRoofline

def totalTensorBytes : Nat := 1091380480
def q6HeadBytes : Nat := 215040000
def q4HeadBytes : Nat := 147456000
def residentWeightBytes : Nat := totalTensorBytes - (q6HeadBytes - q4HeadBytes)

def maxMemoryBytesPerSec : Nat := 42656000000
def flopsPerToken : Nat := 3457000000
def avx2IssueFloopsPerSec : Nat := 4 * 4400000000 * 3 * 32

-- Check the byte accounting exactly.
theorem resident_weight_bytes_eq :
    residentWeightBytes = 1023796480 := by decide

-- A 10x decode speedup from the measured ~16.5 tok/s requires 165 tok/s.
-- Even ignoring KV-cache traffic and assuming 100% of theoretical DDR peak,
-- that requires more bytes/s than the memory bus can physically deliver.
theorem decode_10x_exceeds_dram_bus :
    165 * residentWeightBytes > maxMemoryBytesPerSec := by decide

-- Consequently, under the theoretical bus peak no decode rate >= 42 tok/s
-- is possible at all (let alone 165 tok/s).
theorem decode_rate_lt_42
    (tokPerSec : Nat)
    (hTraffic : tokPerSec * residentWeightBytes <= maxMemoryBytesPerSec) :
    tokPerSec < 42 := by
  by_cases hLt : tokPerSec < 42
  · exact hLt
  · have hGe : 42 <= tokPerSec := Nat.le_of_not_gt hLt
    have hMul : 42 * residentWeightBytes <= tokPerSec * residentWeightBytes :=
      Nat.mul_le_mul_right residentWeightBytes hGe
    have hLe : 42 * residentWeightBytes <= maxMemoryBytesPerSec :=
      Nat.le_trans hMul hTraffic
    have hGt : maxMemoryBytesPerSec < 42 * residentWeightBytes := by decide
    exact absurd hLe (Nat.not_le_of_gt hGt)

-- 10x prefill from even the conservative 65 tok/s baseline is 650 tok/s,
-- requiring more than the absolute AVX2 issue-rate upper bound.
theorem prefill_10x_exceeds_avx2_issue_bound :
    650 * flopsPerToken > avx2IssueFloopsPerSec := by decide

-- Therefore no kernel implementation can reach 10x on either the decode or
-- prefill metric on this hardware while preserving the dense Q4_K_M model.
theorem no_10x_exact_inference :
    (165 * residentWeightBytes > maxMemoryBytesPerSec) ∧
    (650 * flopsPerToken > avx2IssueFloopsPerSec) := by
  constructor <;> decide

end BrrRoofline
