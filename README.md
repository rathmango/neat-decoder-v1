# Mingyu Jeong · Sparse QAT Hybrid SNN and Dual PoT Filter Bank

This submission implements a single-netlist event-driven intracortical motor decoder (`neat_decoder`) estimating horizontal and vertical finger velocity every 4 ms from 96-electrode spike events on Sky130 (`sky130_fd_sc_hd`, 200 ns clock, no SRAM). One synthesized and routed circuit serves all three challenge sessions (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`), loading session-specific input projections, spiking biases, readout tables, and branch-mixing shifts through the configuration port.

## Self-Evaluation Summary (LibreLane 3.0.16 / Sky130A)

| Session | Full-Test Python Integer `R²` (`x` / `y`, Bins) | Routed Power (`µW`, 5,000 bins) | `cycles/bin` | Empty-Stream `R²` (5,000 bins) | Zero-Image `R²` (5,000 bins) | `RTL == SV == GLS` (5,000 bins) |
|---|---:|---:|---:|---:|---:|---|
| `indy_20160622_01` | `0.8291` (`0.8368` / `0.8214`, `132,745`) | `9.352` (`1.283` leak / `8.069` dyn) | `62.76` | `-0.00214` | `-0.00202` | exact (`5,000/5,000`) |
| `indy_20160630_01` | `0.6849` (`0.5960` / `0.7738`, `107,444`) | `7.427` (`1.281` leak / `6.146` dyn) | `50.53` | `-0.00049` | `-0.00019` | exact (`5,000/5,000`) |
| `indy_20170131_02` | `0.7956` (`0.8046` / `0.7866`, `52,116`) | `7.602` (`1.283` leak / `6.318` dyn) | `50.83` | `+0.00103` | `-0.00023` | exact (`5,000/5,000`) |
| **3-Session Mean / Max** | **`0.7699`** (`292,305` bins total) | **`8.127 µW`** (`≤ 10.0 µW` limit) | **`54.70`** | **max `+0.00103`** (`≤ 0.1`) | **max `-0.00019`** | **3/3 exact (`15,000/15,000`)** |

*Measurement scope note:* Full-test `R²` over all `292,305` bins was computed using the bit-exact Python integer model (scored with `tb/score.py`), rather than full-block Verilog simulation, because full-block `vvp` simulation is deferred to the official evaluation host. Hardware equivalence (`RTL == --synth-view == routed GLS`) was verified bin-for-bin over all `5,000` test bins of all three sessions (`15,000/15,000` exact matches; `0` mismatches, `0` SDF errors, `0` overruns). Diagnostic `power_by_class` bucket sums differ by `~0.03 µW` from official `measure.json.p_total_uW`, which is the reported competition metric above.

- **Competition-Flow Physical Acceptance (`flow/harden.sh`, `u20_hold0.4`, 20% target utilisation):** Initial `u20` (`0.3 ns` hold margin) rejected on `-0.061 ns` fast-corner hold slack; automatic retry `u20_hold0.4` (`0.4 ns` hold margin) **accepted across all 9/9 PVT corners** (`hold_ws = +0.0397 ns` at `max_ff_n40C_1v95`, `setup_ws = +114.98 ns` at `max_ss_100C_1v60`), `284,741` non-physical standard cells (`≤ 300,000`), `11.043 mm²` die area, `28.6%` final utilisation, `0` DRC errors, `0` PDN violations, `0` unmapped cells, `0` unclocked register pins, `0` SPEF unmatched nets (`4,153` antenna-violating nets; competition evaluation checks non-manufacturing acceptance per `RULES.md §7`).
- **Deterministic Offline Regeneration (`evaluate/regenerate.sh`):** The pre-release VM snapshot completed training in `38 min` (`≤ 48 h` limit) using the official regeneration flow and reproduced all `3/3` sessions `identical`. All submitted `rtl/` and `rtl/gen/` artifacts remain byte-identical to that snapshot; subsequent release-hygiene edits in `pipeline/` removed two unused exploration scripts, isolated ambient shell defaults, and tightened sandbox flag validation without altering training or generation math.

## Hardware Architecture

1. **Shielded 10-Root-ICG Two-Level Clock-Gated Configuration & Inference Topology:**
   - Exactly **10 root clock gates** (`sky130_fd_sc_hd__dlclkp_1`) connect directly to root `clk` (`u_icg_q`, `u_icg_cap`, `u_filter_readout.{u_icg_o,u_icg_o2}`, and per-branch `{u_icg_core,u_icg_wr}` across `u_fb_a`, `u_fb_b`, `u_snn`), driving `631` depth-2 leaf/config clock gates (`641` total clock gates matching `power_by_class`, `max nesting depth == 2`, `0` depth-3+ cascades, `0` source-level `edfxtp_1` enabled flip-flops).
   - Root clock-tree power is `0.188–0.233 µW` (`52` classified root clock cells across all three sessions).
   - Configuration words stream through depth-1 `wr_clk` staging shift registers and commit into balanced depth-2 `dfxtp_1` banks (`128`–`192` flip-flops per `dlclkp_1`).
   - All audited forward depth-0-to-depth-1/2, depth-1-to-depth-2, and configuration-staging-to-bank crossings satisfy the source-level hold-shield requirements with silicon `neat_hold` (`sky130_fd_sc_hd__dlygate4sd3_1` chains): `N=8` on all `512` exported staging bits (`4,096` delay cells across `29,952` checked cross-ICG paths) plus `cfg_data`/`cfg_addr`, `N=6` on depth-0/primary-input crossings (`en_r`, `tick_r`, `reset`, `ev_ch`, `ev_take`, `commit`, `hp_pending`, `qx`/`qy`), and `N=4` on all depth-1 `core_clk` to depth-2 leaf control crossings.
2. **Three Sparse Recurrent Spiking Groups (`240` Nominal Slots / `230` Deployed Live LIF Neurons):**
   - Three block-diagonal `80`-slot groups (`80 / 76 / 74` live neurons via `NEAT_LIVE`) with diverse leak shifts (`3,4,5; 4,5,6; 5,6,7`) process incoming electrode events and intra-group recurrent spikes (`18,361` nonzero grid-8 weights: `10,134` input + `8,227` recurrent, `~56.5%` deployed block-level sparsity) using 24-column factored OR-tree Sky130 hardwired ROMs (`neat_weights.vh`), per-neuron positive membrane bound elimination (`NEAT_V_HI_SAFE`, `240/240` safe, max bound `3,566`), and per-neuron event-driven clock gating.
3. **Two Asymmetric Time-Shared Power-of-Two Filter Banks (`2 x [96 -> 20 -> 80 -> 96 -> 48]`):**
   - Bank A (`ks = (3, 4, 5, 6, 8)`) and Bank B (`ks = (3, 4, 5, 7, 9)`) project 96 channels onto 20 signed 4-bit channels, update five causal leaky stages over four time-shared cycles, apply feature dead-bands `(2, 2, 1, 2)`, and propagate changed activations only through two shared signed power-of-two (`{0, ±1, ±2, ±4}`) hidden layers (`96` and `48` units) with gated upper accumulator slices.
   - Both banks sum their signed readout dot products before shared 4-tap temporal readout integrators (`taps = (0, 2, 4, 7)`, `scales = (0, 1, 2, 4)`) and a high-pass baseline drift filter (`shift = 11`), then combine with the spiking readout via per-axis shifts `(QX, QY)`.

## Deterministic Offline Training & RTL Generation Pipeline

All training and RTL generation run offline on a single CPU thread (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `PYTHONHASHSEED=0`, plus x86_64 AVX2 determinism flags when running on x86_64) using only permitted training/validation splits from `data/sandbox/*.npz` (`test_labels_hidden == True`, requiring PyTorch with `torch.jit.script`).

1. **Sparsity-Aware Grid-8 SNN QAT (`pipeline/snn_train.py`):**
   - Trains three 80-neuron LIF members via deterministic manual BPTT (`3,000` steps), followed by a `600`-step grid-8 (`{-120, -112, ..., 120}`) quantization-aware continuation with ramped per-member magnitude quantile sparsity (`55%` QAT target on `W1` and `Wr`) to reduce active neuron clock pulses and hardwired ROM gates while adapting surviving weights and biases.
2. **Dual Asymmetric GamAM-PoT3 Filter-Bank QAT (`pipeline/fb_train.py`):**
   - Trains two independent 3-bit power-of-two filter-bank networks (`3,200` steps, recency weighting `120,000`, coarse L1 QAT) with 4-bit per-session input projections and exponential moving-average weights.
3. **Pruning, Exact-Raster Post-Prune Readout Refit, and Bounds Verification (`pipeline/fit.py`):**
   - Replays the integer SNN and filter banks from reset on each permitted split, removes silent neurons across all three sessions and weak recurrent weights (`|Wr| <= 8`), replays the exact deployed pruned SNN from reset, fits the grouped temporal-covariance directional ridge readout (`age = 1.7`), verifies 29-bit readout and filter register bounds, and fits per-session affine constants.
4. **Shared Header & Session Image Generation (`pipeline/hybrid_gen.py`, `pipeline/gen_rtl.py`):**
   - Emits session-invariant `neat_config.vh` and factored Sky130 standard-cell `neat_weights.vh` alongside session-specific `neat_weights.hex` (`0x0000`: filter bank A, `0x0400`: SNN biases and `W2`, `0x0800`: mixing shifts `Q`, `0x0c00`: filter bank B) and `affine.json`, updating `submission.json` (`sessions.<s>.affine` only, preserving `team`).

### Reproduction Commands

Official `evaluate/regenerate.sh` two-step interface (defaults locked to `arm=4a`, `split=trainval`, `seed-set=s0`, ignoring ambient shell `ARM`/`SPLIT`/`SEED_SET` variables):

```bash
bash pipeline/run_pipeline.sh train /path/to/data/sandbox
for s in indy_20160622_01 indy_20160630_01 indy_20170131_02; do
  bash pipeline/run_pipeline.sh generate "$s"
done
```

Single-command regeneration (`all`, reading `--data-dir` or `NEAT_DATA`):

```bash
bash pipeline/run_pipeline.sh --data-dir /path/to/data/sandbox
```

## What We Learned

- **Shielded 10-root-ICG clock hierarchy controls both root clock power and 9/9-corner hold closure:** Reducing root clock gates to `10` (`52` classified root clock cells, `0.188–0.233 µW`) while explicitly protecting all audited forward crossings (`512` exported configuration staging bits at `N=8` `dlygate4sd3_1`, depth-0 inputs at `N=6`, and depth-1->2 controls at `N=4`) closed all nine Sky130 timing corners (`+0.0397 ns` worst hold slack in `u20_hold0.4`) and delivered `8.127 µW` 3-session mean routed power (`1.873 µW` below the `10.0 µW` eligibility limit).
- **Per-neuron event-driven clock-gate activity governs SNN sparsity tradeoffs:** Targeting `55%` SNN sparsity during grid-8 QAT (`~56.5%` deployed block-level sparsity, `18,361` nonzero synapses, `230` live neurons) limits depth-2 neuron clock-gate firing while preserving high decoding accuracy across all three sessions (`0.7699` 3-session mean Python integer test `R²`, `0.8291` on `indy_20160622_01`).

## Attribution & License

Released under the **Apache License, Version 2.0** (`LICENSE`). This work builds directly upon open-source Apache-2.0 submissions in the NEAT Open Hardware Challenge ecosystem:

- **Hyper Grey** (*Three-bank directional readout* / `hypergrey_3`): dual filter-bank hybrid organization, grid-8 SNN continuation, grouped temporal-covariance directional readout, 24-column shared-OR factored Sky130 ROM synthesis, gated upper accumulator slices, and positive membrane voltage bounds.
- **MASIHA** (`masiha_3`): event-driven hybrid SNN + filter-bank decoder integration, per-session configurable 4-bit filter projections, feature dead-band gating, and `rtl/neat_clkgate.v` / `rtl/neat_hold.v` cell wrappers.
- **Akshobhya** (`akshobhya_2`): `3 x 80` multi-member recurrent SNN training recipe and low-power neuron/accumulator structures.
- **smallwave** (`smallwave_1` / *SNN-FB*): event-driven filter-bank RTL (`hyb_fb.v`), change-only hidden-layer scheduling, sign-magnitude power-of-two arithmetic, and bit-exact integer reference structure.
- **J.d'Arc (Bo Chen)** (`jdarc_1` / *GamAM-MLP*): multi-timescale causal filter bank and 3-bit power-of-two QAT training methodology.
- **NEAT Open Hardware Challenge Organizers**: challenge baseline, testbench, and open evaluation flow.

*Note on inherited RTL comments:* Several inline comments in `rtl/neat_snn.v`, `rtl/neat_fb.v`, and `rtl/neat_hold.v` (e.g., references to earlier upstream entries, `pipeline/snn_m2.py`, or a `3.05 mm × 3.06 mm` layout) are historical notes inherited from the cited Apache-2.0 upstream sources and are left untouched so `rtl/` remains byte-identical to the hardened layout.

Modifications by Mingyu Jeong (`rathmango`) include shielded 10-root-ICG two-level banked configuration and functional clock-gate restructuring, multi-corner `neat_hold` control/staging/configuration shielding, sparsity-aware grid-8 SNN QAT with post-prune exact-raster directional readout refitting, and asymmetric dual-timescale 4-tap filter fusion.
