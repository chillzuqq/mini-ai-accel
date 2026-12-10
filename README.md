# Mini AI Accelerator: Code to Layout

A signed **INT8 multiply-accumulate (MAC) unit**, the core building block of neural-network accelerators such as Google's TPU, designed in Verilog, verified with a self-checking testbench, and taken through a complete **RTL-to-GDS** flow on the open-source **SkyWater SKY130** process using **OpenLane**.

> 🚧 **Work in progress.** Specification, RTL and verification are complete (all tests pass); the physical layout is in progress. See [Status](#status).

---

## Why this project

Neural-network inference is dominated by matrix multiplications and convolutions, and both reduce to dot products, which reduce to repeated multiply-accumulate operations:

```
acc ← acc + a × b
```

Production inference hardware runs this in 8-bit integers with a 32-bit accumulator because it's much cheaper in energy and area than floating point while keeping accuracy close to it. This repo builds one such MAC from scratch and carries it all the way to a manufacturable layout, to learn every stage of the digital chip-design flow:

**RTL → simulation → synthesis → floorplan → placement → clock tree → routing → sign-off (DRC, LVS, STA)**

📄 **Full design specification, with the reasoning and references behind every choice: [`spec.md`](spec.md)**

---

## Design at a glance

| Feature | Choice |
|---|---|
| Operands | Signed INT8 (`a`, `b`), full range [−128, 127] |
| Accumulator | Signed INT32, two's-complement wrap |
| Overflow-free range | ≥ 131,071 consecutive accumulations (exact worst case) |
| Throughput | 1 MAC per clock cycle |
| Pipeline | 1 stage (v1.0); 2-stage version planned (v1.1) |
| Restart | `clr` + `en` in the same cycle starts a new dot product with no idle cycle |
| Reset | Synchronous, active-low |
| Outputs | Fully registered (`acc[31:0]`, `valid`) |
| Process | SkyWater SKY130, `sky130_fd_sc_hd` standard cells |
| Flow | OpenLane (Yosys, OpenROAD, Magic, Netgen, KLayout) |

```
 a[7:0] ─┐
         ├─► 8×8 signed multiply ─► sign-extend ─► 32-bit add ─► acc register ─► acc[31:0]
 b[7:0] ─┘                                             ▲               │
                                                       └───────────────┘
 clr, en ─► next-state control (hold / clear / load / accumulate)       valid ─►
```

---

## Status

| # | Milestone | Target | Status |
|---|---|---|---|
| M1 | Spec written; toolchain installed; OpenLane example runs end to end | 6 Dec 2026 | ✅ Done |
| M2 | MAC RTL passes ≥ 10,000 random vectors + directed corner cases | 13 Dec 2026 | ✅ Done |
| M3 | First GDS layout of the MAC | 20 Dec 2026 | ⏳ In progress |
| M4 | Timing-clean, measured, documented; tagged `v1.0` | 27 Dec 2026 | ⬜ |
| — | *Stretch:* 4×4 systolic array of MAC processing elements | — | ⬜ |

---

## Results

*To be filled in at M4.*

| Metric | v1.0 (1-stage) | v1.1 (2-stage) |
|---|---|---|
| Cell count | | |
| Core area (µm²) | | |
| fmax (MHz) | | |
| Power @ fmax (mW, tool estimate) | | |
| Energy per MAC (pJ) | | |

Sign-off target: 0 DRC errors, clean LVS, no antenna violations, non-negative setup and hold slack.

---

## Repository structure

```
mini-ai-accel/
├── spec.md          # Design specification and rationale
├── rtl/             # Verilog source (mac.v)
├── tb/              # Self-checking testbench (tb_mac.v) and GTKWave layout (tb_mac.gtkw)
├── openlane/        # OpenLane configuration (config.json)
└── docs/            # Block diagram, layout screenshots, reports
```

---

## Toolchain

| Tool | Purpose |
|---|---|
| Icarus Verilog + GTKWave | Simulation and waveform viewing |
| Verilator | Linting (`-Wall`, zero warnings policy) |
| Yosys | Quick synthesis and cell-count checks |
| OpenLane (Docker) + SKY130 PDK | Full RTL-to-GDS flow |
| KLayout | GDS layout viewing |

Developed on Windows 11 with WSL2 (Ubuntu 24.04) and Docker Desktop.

---

## Reproduce

### Prerequisites
Ubuntu 22.04/24.04 (native or WSL2), Docker, and:
```bash
sudo apt install -y git make python3 iverilog gtkwave verilator yosys klayout
```
plus [OpenLane](https://github.com/The-OpenROAD-Project/OpenLane) installed per its README.

### Lint and simulate
Run from the repository root:
```bash
verilator --lint-only -Wall rtl/mac.v                       # expect no output (0 warnings)
iverilog -g2012 -o sim tb/tb_mac.v rtl/mac.v && vvp sim     # expect PASS on the last lines
gtkwave tb_mac.vcd tb/tb_mac.gtkw &                         # opens zoomed on test T3
```
The saved GTKWave layout shows operands and accumulator in signed decimal and the current test name as text. To inspect T6 (reset priority), set the view to 595–670 ns.

### Run the physical flow
```bash
# from your OpenLane directory, with this repo's openlane/ folder copied to designs/mac
make mount
./flow.tcl -design mac
```
The final layout appears in `designs/mac/runs/<run>/results/final/gds/`.

*The lint and simulation commands are tested. The physical-flow commands will be finalised at M3.*

---

## Verification approach

The testbench keeps an independent 64-bit golden model and compares the DUT's `acc` and `valid` against it **every cycle**. Directed tests also check values copied directly from the spec, so the golden model is cross-checked too. Details in [`spec.md` §7](spec.md#7-verification-plan).

| Test | Checks | Result |
|---|---|---|
| T1 | 20,000 biased-random cycles (fixed seed 2026) | ✅ |
| T2 | Sign handling, incl. the −128 × −128 = 2¹⁴ corner and negative products in the accumulate path | ✅ |
| T3 | `clr` + `en` in the same cycle restarts with no idle cycle | ✅ |
| T4 | Clear only | ✅ |
| T5 | Hold for 25 cycles with changing inputs; `valid` stays 0 | ✅ |
| T6 | Reset has priority over `clr`/`en`, and is synchronous (checked mid-cycle) | ✅ |
| T7 | Exact overflow boundary: 131,071 products reach 2³¹ − 16,384, the next one wraps to −2³¹ | ✅ |
| T8 | Example waveform from spec §4.3 | ✅ |

**Result:** 151,140 cycles checked, 0 errors, `PASS`. Verilator `-Wall` lint is clean.

The testbench was also run against six deliberately broken versions of the MAC (unsigned accumulator, swapped clear/hold, wrong `valid`, asynchronous reset, wrong reset priority, restart loading 0). It reported `FAIL` for every one, which shows the tests can actually catch these bugs.

---

## References

Key sources behind the design decisions (full list in [`spec.md`](spec.md#references)):

- N. P. Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, ISCA 2017
- B. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018
- M. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC 2014
- V. Sze et al., *Efficient Processing of Deep Neural Networks: A Tutorial and Survey*, Proc. IEEE 2017
- H. T. Kung, *Why Systolic Architectures?*, IEEE Computer 1982

---

## Author

**Faiq Varian Gamal Hasan**, B.Eng. Robotics & Artificial Intelligence Engineering, Universitas Airlangga
