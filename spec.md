# MAC Unit Specification: Mini AI Accelerator (P1)

| | |
|---|---|
| **Author** | Faiq Varian Gamal Hasan |
| **Version** | 0.1 (draft, 5 Dec 2026) |
| **Target** | SkyWater SKY130, `sky130_fd_sc_hd` standard cells, OpenLane RTL-to-GDS flow |
| **Status** | Spec frozen for v1.0; RTL, verification (M2) and sign-off-clean layout at 50 MHz (M3) complete; fmax sweep in progress (M4) |

---

## 1. Purpose and context

Neural-network inference consists almost entirely of matrix multiplications (fully connected layers) and convolutions. Both reduce to **dot products**, and a dot product is a chain of **multiply-accumulate (MAC)** operations:

```
y = Σ (aᵢ × bᵢ)      →      acc ← acc + a × b   (repeated N times)
```

This is why the MAC is the basic compute element of DNN accelerators [6]. Google's first TPU, for example, is built around a matrix unit of 65,536 8-bit MACs [1]. This project designs **one** MAC unit, verifies it, and takes it to a DRC/LVS-clean GDS layout. It is a small but complete model of what sits at each grid point of a real accelerator's compute array.

**Abstraction stack this block lives in:**

```
DNN layer (conv / FC)
  └─ GEMM (matrix × matrix)
       └─ dot product (row · column)
            └─ MAC: acc ← acc + a × b      ← this block
                 └─ 8×8 signed multiplier + 32-bit adder + 32-bit register
```

---

## 2. Feature summary

- Signed **INT8 × INT8** multiply, accumulated into a signed **INT32** register
- **Single clock domain**, rising-edge triggered
- **1-cycle throughput**: one new (a, b) pair accepted every clock
- **Synchronous, active-low reset**
- **`clr` restarts a dot product without a bubble cycle** (clear and accumulate can happen in the same cycle)
- **Two's-complement wrap-around** on overflow (no saturation); overflow cannot happen within the guaranteed operating range in §5

---

## 3. Interface

| Port | Dir | Width | Type | Description |
|---|---|---|---|---|
| `clk` | in | 1 | — | Clock. All state changes on the rising edge. |
| `rst_n` | in | 1 | — | Synchronous active-low reset. Highest priority. |
| `en` | in | 1 | — | Accumulate enable: include `a × b` this cycle. |
| `clr` | in | 1 | — | Start a new dot product (discard the old accumulator value). |
| `a` | in | 8 | signed | Operand A (activation), two's complement, range [−128, 127]. |
| `b` | in | 8 | signed | Operand B (weight), two's complement, range [−128, 127]. |
| `acc` | out | 32 | signed | Accumulator value, registered output. |
| `valid` | out | 1 | — | High for one cycle after any cycle in which `en` = 1 (i.e. `acc` has just absorbed a new product). |

All outputs come directly from flip-flops, so there's no combinational path from inputs to outputs. That makes timing at the block boundary easy to close when this MAC is later instantiated inside a processing element or systolic array.

---

## 4. Functional behaviour

### 4.1 Next-state table (evaluated on each rising edge of `clk`)

| `rst_n` | `clr` | `en` | `acc` next | `valid` next | Meaning |
|:-:|:-:|:-:|---|:-:|---|
| 0 | x | x | 0 | 0 | Reset |
| 1 | 1 | 1 | `a × b` | 1 | Start a new dot product **with** its first term |
| 1 | 1 | 0 | 0 | 0 | Clear only |
| 1 | 0 | 1 | `acc + a × b` | 1 | Accumulate |
| 1 | 0 | 0 | `acc` (hold) | 0 | Idle |

**Priority:** `rst_n` > `clr` > `en`.

**Why `clr` and `en` together load `a × b` instead of 0:** if clearing took its own cycle, every new dot product would cost one idle cycle. For short dot products (e.g. a 3×3 depthwise kernel = 9 MACs) that's a 10% throughput loss. Loading the first product directly removes the bubble, so back-to-back dot products stream at full rate.

### 4.2 Arithmetic definition

```
product[15:0] = $signed(a) * $signed(b)          // 16-bit signed, exact
acc_next      = acc + sign_extend_32(product)    // modulo 2^32
```

The product must be **sign-extended** to 32 bits before the add. In Verilog, if any operand in an expression is unsigned, the whole expression becomes unsigned, and negative products would then be zero-extended. That's the most common bug in this kind of design, so it's called out explicitly in the RTL and covered by directed tests (§7).

### 4.3 Example waveform: two back-to-back dot products

Dot product 1: `[1, 2, 3] · [4, 5, 6] = 32`. Dot product 2 starts immediately with `(−128) × (−128)`.

```
cycle    :   0     1     2     3     4
clr      :   1     0     0     1     0
en       :   1     1     1     1     0
a        :   1     2     3   -128    -
b        :   4     5     6   -128    -
---------------------------------------------- (values after the rising edge that ends the cycle)
acc      :   4    14    32  16384  16384
valid    :   1     1     1     1     0
```

---

## 5. Number format and accumulator sizing

### 5.1 Why INT8 operands

- **It's the standard inference format.** Integer-only inference runs convolutions on 8-bit integer operands with a 32-bit integer accumulator, and reaches accuracy close to floating point [2]. TensorFlow Lite / LiteRT's quantization spec, which is written for hardware developers, uses int8 two's-complement values for weights and activations [3].
- **It's much cheaper in silicon.** In Horowitz's 45 nm energy table, an 8-bit multiply costs 0.2 pJ, compared with 3.1 pJ for a 32-bit integer multiply and 3.7 pJ for a 32-bit float multiply [4]. The TPU paper reports 8-bit integer multipliers at about 6× less energy and 6× less area than IEEE FP16 multipliers [1]. (SKY130 is a 130 nm process, so absolute numbers differ; the ratios are what matter.)
- **Industry hardware is built around it.** NVIDIA lists INT8 inputs with INT32 accumulation as giving 16× the math throughput of FP32 on Turing GPUs [5].

### 5.2 Product width: 16 bits, and why −128 matters

| Case | Product | Needs |
|---|---|---|
| 127 × 127 | +16,129 | 15-bit signed |
| −128 × 127 | −16,256 | 15-bit signed |
| **−128 × −128** | **+16,384 = 2¹⁴** | **16-bit signed**, the only case that does |

So the product range is [−16,256, +16,384], and the multiplier output must be 16 bits wide. Real quantization schemes often restrict **weights** to [−127, 127] precisely to avoid this one corner [3], which keeps every product strictly below 2¹⁴ in magnitude [2]. This MAC accepts the full [−128, 127] range on both inputs so that it is correct for any int8 data. That's why −128 × −128 is a mandatory directed test.

### 5.3 Accumulator width: 32 bits

A 32-bit signed accumulator covers [−2³¹, 2³¹ − 1].

- **Rule-of-thumb bound:** 32 − 16 = 16 guard bits → at least **2¹⁶ = 65,536** products can be summed without overflow.
- **Exact worst case:** every product = +16,384 → overflow after ⌊(2³¹ − 1) / 2¹⁴⌋ = **131,071** products. With TFLite-style symmetric weights (max |product| = 16,256), the bound rises to 132,104.

**Is that enough in practice?** The length of a dot product equals a layer's fan-in. Examples:

| Layer | Fan-in (products per output) |
|---|---|
| 3×3 conv, 512 input channels (ResNet-50, last stage) | 4,608 |
| VGG-16 first FC layer (7×7×512 input) | 25,088 |
| Guaranteed safe limit of this MAC | 131,071 |

Every common layer fits with a large margin, which matches why int32 is the standard accumulator for int8 inference [2], [5].

**Why not narrower?** A 24-bit accumulator gives only 8 guard bits (≈ 256 to 512 products), which a single 3×3×512 conv already exceeds. **Why not wider?** More flip-flops and a longer carry chain for no practical gain.

### 5.4 Overflow policy: wrap, don't saturate

Overflow is two's-complement wrap-around (modulo 2³²). Saturation would put a compare-and-select stage on the critical path and cost area, while §5.3 shows overflow can't occur within the stated operating range. Going beyond 131,071 accumulations without `clr` is defined as **outside the operating range**. The behaviour there is still deterministic (wrap), and a directed test documents it.

---

## 6. Micro-architecture

### 6.1 Block diagram (v1.0, single stage)

```
            a[7:0] ─┐
                    ├─► [ 8×8 signed ] ─► product[15:0] ─► [ sign-ext ] ─┐
            b[7:0] ─┘    [ multiplier ]                    [ to 32 bit ] │
                                                                         ▼
                                                    ┌───────────► [ 32-bit adder ]
                                                    │                    │
                                                    │                    ▼
                                         clr ─► [ next-state mux: hold / 0 / product / sum ]
                                         en  ─►                          │
                                                    │                    ▼
                                                    │             ┌─────────────┐
                                                    └─────────────┤ acc_q[31:0] │──► acc[31:0]
                                                                  └─────────────┘
                                         en ───────────────────► [ valid_q ] ────► valid
```

(A drawn version from draw.io/Excalidraw will replace this in `docs/block_diagram.png`.)

### 6.2 Critical path

```
acc_q (clk→Q) → 32-bit adder (carry chain) → mux → acc_q (setup)
a, b input   → 8×8 multiplier → sign-extend → 32-bit adder → mux → acc_q (setup)
```

The expected critical path is **multiplier + adder in one cycle**. SKY130 standard cells have no hard multiplier, so Yosys builds it from gates (AND gates + adder tree), and it's expected to dominate cell count. I'll check that with `yosys stat` before running place-and-route.

**Result (Yosys, mapped to `sky130_fd_sc_hd`):** full MAC = 626 cells / 4,785 µm²; the 8×8 signed multiplier alone = 294 cells / 2,380 µm² (≈ 50 %); the rest of the MAC (32-bit adder, 33 flip-flops, muxes) = 297 cells / 2,238 µm² (≈ 47 %). The multiplier is the single largest block, about as big as everything else combined.

### 6.3 Planned improvement (v1.1, optional): 2-stage pipeline

Register `product` between the multiplier and the adder:

| | v1.0 (1-stage) | v1.1 (2-stage) |
|---|---|---|
| Latency (`a,b` → `acc`) | 1 cycle | 2 cycles |
| Throughput | 1 MAC / cycle | 1 MAC / cycle |
| Critical path | mult + add | max(mult, add) |
| Cost | — | +16 product flops, +1 `en` delay flop, `valid` delayed 1 more cycle |

Throughput stays the same and fmax should improve. Measuring that difference is part of the results (§8).

### 6.4 Path to a systolic array (stretch goal)

A processing element (PE) = this MAC + two pass-through registers (`a` → right neighbour, `b` → down neighbour). In a systolic array, each operand fetched from memory is reused by many PEs as it flows through, so many computations happen per memory access [7]. Because the MAC's outputs are fully registered (§3), PEs can be tiled without creating long combinational chains. A 4×4 array is built only if the MAC meets all done criteria by 13 Dec.

---

## 7. Verification plan

**Reference model:** the testbench keeps its own 64-bit signed golden accumulator (no overflow possible in the model), applies the same next-state table as §4.1, and compares `acc` (modulo 2³²) and `valid` against the DUT **every cycle**. Any mismatch increments an error counter and prints the cycle, inputs and both values. The test ends with `PASS` only if errors = 0.

| # | Test | Purpose |
|---|---|---|
| T1 | ≥ 10,000 random cycles: random `a`, `b`, `en`, `clr` (with `clr` biased low so long sums happen) | General correctness |
| T2 | −128 × −128, −128 × 127, 127 × −128, 127 × 127, 0 × x | Sign handling and the 2¹⁴ corner |
| T3 | `clr` = 1 and `en` = 1 in the same cycle | Bubble-free restart (§4.1) |
| T4 | `clr` = 1, `en` = 0 | Clear-only |
| T5 | `en` = 0 for many cycles | Hold behaviour; `valid` stays 0 |
| T6 | `rst_n` asserted mid-accumulation | Reset priority over `clr`/`en` |
| T7 | 131,071 × (−128 × −128), then one more | Exact overflow boundary: last safe value = 2³¹ − 16,384, then documented wrap |
| T8 | Example waveform of §4.3 | Spec and RTL agree on the documented example |

**Static checks:** `verilator --lint-only -Wall` with zero warnings.
**Waveform check:** inspect T3 and T6 by eye in GTKWave.

---

## 8. Physical implementation targets

| Item | Target / method |
|---|---|
| Flow | OpenLane (Docker), `sky130_fd_sc_hd` |
| Initial clock | `CLOCK_PERIOD = 20` ns (50 MHz), a safe starting point |
| Utilisation | `FP_CORE_UTIL = 40` % (lower it first if routing fails) |
| Sign-off | DRC = 0, LVS clean, no antenna violations, setup and hold slack ≥ 0 |
| fmax | Sweep `CLOCK_PERIOD` downward (20 → 15 → 12 → 10 ns …); report the last value with positive setup slack |

**Results table (filled in at M4):**

| Metric | v1.0 (1-stage) | v1.1 (2-stage) |
|---|---|---|
| Cell count | | |
| Core area (µm²) | | |
| fmax (MHz) | | |
| Power @ fmax (mW, tool estimate, default activity) | | |
| Energy per MAC (pJ) = power / fmax | | |

Power figures are OpenLane/OpenROAD estimates with default switching activity, not silicon measurements.

---

## 9. Out of scope for v1.0 (and why)

| Not included | Reason / future work |
|---|---|
| Saturating accumulator | Not needed in the operating range (§5.3); would lengthen the critical path |
| Requantization (int32 → int8, scale + shift) | Belongs after the accumulator in a full layer pipeline [2]; candidate for v2 |
| Bias add | Same as above: an int32 add at the end of the dot product [3] |
| Overflow flag | Possible v1.2: sticky bit on sign-bit carry mismatch |
| Tiny Tapeout pinout | TT exposes far fewer I/O pins than the 20 inputs + 33 outputs here; a tapeout would need a wrapper that loads operands and reads `acc` out over several cycles |

---

## 10. Done criteria (from project plan)

- [x] Testbench passes ≥ 10,000 random vectors plus all directed tests T2 to T8
- [x] GDS with 0 DRC errors and clean LVS
- [ ] Positive timing slack at the reported fmax
- [ ] README that a stranger can follow to reproduce

---

## References

1. N. P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit," *Proc. ISCA*, 2017. doi:10.1145/3079856.3080246
2. B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference," *Proc. CVPR*, 2018, pp. 2704–2713 (incl. supplementary Appendix B). arXiv:1712.05877
3. Google, "LiteRT (TensorFlow Lite) 8-bit quantization specification." https://developers.google.com/edge/litert/models/quantization_spec
4. M. Horowitz, "Computing's Energy Problem (and what we can do about it)," *IEEE ISSCC*, 2014, pp. 10–14. doi:10.1109/ISSCC.2014.6757323
5. H. Wu, P. Judd, X. Zhang, M. Isaev, P. Micikevicius, "Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation," NVIDIA, 2020. arXiv:2004.09602
6. V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer, "Efficient Processing of Deep Neural Networks: A Tutorial and Survey," *Proc. IEEE*, vol. 105, no. 12, 2017. doi:10.1109/JPROC.2017.2761740
7. H. T. Kung, "Why Systolic Architectures?" *IEEE Computer*, vol. 15, no. 1, pp. 37–46, 1982. doi:10.1109/MC.1982.1653825
8. SkyWater SKY130 open PDK (github.com/google/skywater-pdk) and OpenLane (github.com/The-OpenROAD-Project/OpenLane)
