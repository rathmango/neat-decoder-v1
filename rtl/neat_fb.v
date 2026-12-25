// Modified for MASIHA_3-style 2-level clock hierarchy (only u_icg_core and u_icg_wr on root clk per FB, u_icg_o and u_icg_o2 on root clk in shared readout, strict max_depth == 2), explicit neat_hold silicon shields on every depth-0->1/2 and depth-1->2 crossing, plain dfxtp_1 banks, and optional 4-tap/asymmetric FB parameterization (Apache-2.0).
// Modified by Hyper Grey to share filter arithmetic and gate upper accumulator bits.
// Adapted from MASIHA's Apache-2.0 release for two filter instances that expose their dot products to the shared readout.
`timescale 1ns/1ps
`include "neat_config.vh"       // generated: geometry, output shifts and feature dead-bands of both filter banks
// neat_fb: the filter-bank part of the hybrid decoder. A filter bank before a small network with power-of-two
// weights (96 -> 20 sums -> 80 filter features -> 96 -> 48, ReLU), ending in six (or eight) read-out dot products.
//
// Where it comes from. The circuit is rtl/hyb_fb.v of smallwave's entry SNN-FB (Apache-2.0): the filter channel
// (neat_fb_ch), the neuron (neat_fb_nrn), the change-only updates of the two layers through one pending mask, the
// registered one-hot row codes, the sign-magnitude broadcast and the read-out products are theirs, unchanged but for
// the names. smallwave credit J.d'Arc's GamAM-MLP (Apache-2.0) for the filter bank before a power-of-two network and
// for the change-only updates. The original neuron adder derives from Akshobhya's
// SNN-FB, lower power (Apache-2.0). Hyper Grey uses full adders on bits 1 through 15,
// gated accumulator slices and five lanes per bank for the signed filter recurrences.
// MASIHA introduced the following changes.
//   * the input matrix is loaded per session (4 bits per weight, 80 bits per input channel) and read through a
//     multiplexer by the event's channel; theirs is fixed logic, the same for the three sessions. The network that
//     runs here is the one of pipeline/fb_train.py, which has one input matrix per session;
//   * the module is a decoder part of its own, with the interface of rtl/neat_snn.v: it takes the configuration
//     words of its address range, accepts an event only when the other part accepts it too (ev_ok), keeps its own
//     core clock gate and clock request, and ends a bin with one out_valid cycle;
//   * a dead-band on the features of the two fast filter stages: a change of one step is not sent to layer 1, it
//     waits until the feature has moved two steps from the value layer 1 holds (DB0..DB3 below). Theirs sends
//     every change.
// The integer model is pipeline/fbs_int.py.
//
// Per bin (all integer):
//   events:  acc[c] += Win[ch][c]                     (in the cycle after the event is taken)
//   tick:    four cycles: five channels per cycle, stage i: z += in - (z >>> K); S = z >>> K
//            (stage 0 and the slow stage 4 take x = acc << XS; stage i takes the new S of stage i-1); acc = 0
//            features f = sat8(round(S >> m)) of stages 0, 1, 3 and 4  -> 4 P features, index q * P + c
//   L1:      for every feature that is sent (|f - ft| >= its block's dead-band; ft: the value last sent):
//            a1[k] += W1[j][k] * (f[j] - ft[j]); then ft[j] = f[j]
//   L2:      h1 = clamp(2 * ((a1 + 16) >> 5), 0, 127); for every h1 that changed: a2 += W2 * dh1; then h1o = h1
//   out:     h2 = clamp((a2 + 8) >> 4, 0, 127); for every changed h2: u[t][axis] += w_ro[t][k][axis] * dh2
//   joint read-out: add the dot products of the two banks before applying the shared temporal read-out.
// Cycles per bin: 9 and one for every sent feature, changed h1 and changed h2.
//
// Configuration (cfg_ready is always 1): word 3 r + w (r = 0..95, w = 0..2) holds the weights 8 w .. 8 w + 7 of
// input channel r, 4 bits each, the first in the lowest bits (word 2 holds four weights); then NRO words with the
// read-out bytes (72 words for 3 taps: w0x, w0y, w3x, w3y, w5x, w5y; 96 words for 4 taps: w0x, w0y, w2x, w2y,
// w3x, w3y, w5x, w5y), the first byte in the lowest bits.
`ifdef NEAT_SYNTH
  `define NEAT_FB_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_FB_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
`ifndef NEAT_FB_RK2
  `define NEAT_FB_RK2 2
`endif
`ifndef NEAT_FB_RK3
  `define NEAT_FB_RK3 4
`endif
`ifndef NEAT_FB_RK5
  `define NEAT_FB_RK5 7
`endif
`ifndef NEAT_FB_S2
  `define NEAT_FB_S2 1
`endif
// The adder cone of a persistent PoT neuron as one combinational module: the next accumulator value, d = acc + (+-)(mag << {0,1,2})
// (two's complement: the term xor'ed with neg, plus neg), zero in reset.
// Hyper Grey uses a chain of full adders for the 16-bit synthesis view.
// The behavioral expression below is the reference for all input combinations.
module neat_fb_nrn_cone #(parameter integer AW = 16, parameter integer DB = 8) (
  input  wire [AW-1:0] acc,
  input  wire [2:0]    code,     // {sign, mag}: mag 0 -> 0, 1 -> x1, 2 -> x2, 3 -> x4
  input  wire          d_sign,
  input  wire [DB-1:0] d_mag,
  input  wire          reset,
  output wire [AW-1:0] d
);
  generate
`ifdef NEAT_SYNTH
    if (AW == 16 && DB == 8) begin : g_net   // 62 cells
      wire carry10, carry11, carry12, carry13, carry14, carry15, carry16, carry2, carry3, carry4;
      wire carry5, carry6, carry7, carry8, carry9, n0, n1, n10, n11, n12;
      wire n13, n16, n17, n2, n22, n23, n30, n37, n44, n51;
      wire n58, n6, n65, n7, n72, n8, n9, sum1, sum10, sum11;
      wire sum12, sum13, sum14, sum15, sum2, sum3, sum4, sum5, sum6, sum7;
      wire sum8, sum9, t1, t2, t3, t4, t5, t6, t7, t8;
      wire t9;
      sky130_fd_sc_hd__inv_1 c0 (.A(reset), .Y(n0));
      sky130_fd_sc_hd__inv_1 c1 (.A(code[1]), .Y(n1));
      sky130_fd_sc_hd__inv_1 c2 (.A(code[0]), .Y(n2));
      sky130_fd_sc_hd__nor2_1 c6 (.A(code[1]), .B(n2), .Y(n6));
      sky130_fd_sc_hd__nand2_1 c7 (.A(d_mag[0]), .B(n6), .Y(n7));
      sky130_fd_sc_hd__nor2_1 c8 (.A(acc[0]), .B(n7), .Y(n8));
      sky130_fd_sc_hd__a21oi_1 c9 (.A1(acc[0]), .A2(n7), .B1(n8), .Y(n9));
      sky130_fd_sc_hd__nor2_1 c10 (.A(reset), .B(n9), .Y(d[0]));
      sky130_fd_sc_hd__nor2_1 c11 (.A(d_sign), .B(code[2]), .Y(n10));
      sky130_fd_sc_hd__a21oi_1 c12 (.A1(d_sign), .A2(code[2]), .B1(n10), .Y(n11));
      sky130_fd_sc_hd__inv_1 c13 (.A(n11), .Y(n12));
      sky130_fd_sc_hd__a21oi_1 c14 (.A1(n7), .A2(n12), .B1(n8), .Y(n13));
      sky130_fd_sc_hd__nor2_1 c17 (.A(n1), .B(code[0]), .Y(n16));
      sky130_fd_sc_hd__nor2_1 c24 (.A(n1), .B(n2), .Y(n22));
      sky130_fd_sc_hd__a22oi_1 c18 (.A1(d_mag[0]), .A2(n16), .B1(d_mag[1]), .B2(n6), .Y(n17));
      sky130_fd_sc_hd__xnor2_1 signed_1 (.A(n17), .B(n11), .Y(t1));
      sky130_fd_sc_hd__a222oi_1 c25 (.A1(d_mag[2]), .A2(n6), .B1(d_mag[1]), .B2(n16), .C1(d_mag[0]), .C2(n22), .Y(n23));
      sky130_fd_sc_hd__xnor2_1 signed_2 (.A(n23), .B(n11), .Y(t2));
      sky130_fd_sc_hd__a222oi_1 c33 (.A1(d_mag[3]), .A2(n6), .B1(d_mag[2]), .B2(n16), .C1(d_mag[1]), .C2(n22), .Y(n30));
      sky130_fd_sc_hd__xnor2_1 signed_3 (.A(n30), .B(n11), .Y(t3));
      sky130_fd_sc_hd__a222oi_1 c41 (.A1(d_mag[4]), .A2(n6), .B1(d_mag[3]), .B2(n16), .C1(d_mag[2]), .C2(n22), .Y(n37));
      sky130_fd_sc_hd__xnor2_1 signed_4 (.A(n37), .B(n11), .Y(t4));
      sky130_fd_sc_hd__a222oi_1 c49 (.A1(d_mag[5]), .A2(n6), .B1(d_mag[4]), .B2(n16), .C1(d_mag[3]), .C2(n22), .Y(n44));
      sky130_fd_sc_hd__xnor2_1 signed_5 (.A(n44), .B(n11), .Y(t5));
      sky130_fd_sc_hd__a222oi_1 c57 (.A1(d_mag[6]), .A2(n6), .B1(d_mag[5]), .B2(n16), .C1(d_mag[4]), .C2(n22), .Y(n51));
      sky130_fd_sc_hd__xnor2_1 signed_6 (.A(n51), .B(n11), .Y(t6));
      sky130_fd_sc_hd__a222oi_1 c65 (.A1(d_mag[7]), .A2(n6), .B1(d_mag[6]), .B2(n16), .C1(d_mag[5]), .C2(n22), .Y(n58));
      sky130_fd_sc_hd__xnor2_1 signed_7 (.A(n58), .B(n11), .Y(t7));
      sky130_fd_sc_hd__a22oi_1 c73 (.A1(d_mag[7]), .A2(n16), .B1(d_mag[6]), .B2(n22), .Y(n65));
      sky130_fd_sc_hd__xnor2_1 signed_8 (.A(n65), .B(n11), .Y(t8));
      sky130_fd_sc_hd__nand2_1 c81 (.A(d_mag[7]), .B(n22), .Y(n72));
      sky130_fd_sc_hd__xnor2_1 signed_9 (.A(n72), .B(n11), .Y(t9));
      sky130_fd_sc_hd__fa_1 add_1 (.A(acc[1]), .B(t1), .CIN(n13), .COUT(carry2), .SUM(sum1));
      sky130_fd_sc_hd__and2_1 clear_1 (.A(sum1), .B(n0), .X(d[1]));
      sky130_fd_sc_hd__fa_1 add_2 (.A(acc[2]), .B(t2), .CIN(carry2), .COUT(carry3), .SUM(sum2));
      sky130_fd_sc_hd__and2_1 clear_2 (.A(sum2), .B(n0), .X(d[2]));
      sky130_fd_sc_hd__fa_1 add_3 (.A(acc[3]), .B(t3), .CIN(carry3), .COUT(carry4), .SUM(sum3));
      sky130_fd_sc_hd__and2_1 clear_3 (.A(sum3), .B(n0), .X(d[3]));
      sky130_fd_sc_hd__fa_1 add_4 (.A(acc[4]), .B(t4), .CIN(carry4), .COUT(carry5), .SUM(sum4));
      sky130_fd_sc_hd__and2_1 clear_4 (.A(sum4), .B(n0), .X(d[4]));
      sky130_fd_sc_hd__fa_1 add_5 (.A(acc[5]), .B(t5), .CIN(carry5), .COUT(carry6), .SUM(sum5));
      sky130_fd_sc_hd__and2_1 clear_5 (.A(sum5), .B(n0), .X(d[5]));
      sky130_fd_sc_hd__fa_1 add_6 (.A(acc[6]), .B(t6), .CIN(carry6), .COUT(carry7), .SUM(sum6));
      sky130_fd_sc_hd__and2_1 clear_6 (.A(sum6), .B(n0), .X(d[6]));
      sky130_fd_sc_hd__fa_1 add_7 (.A(acc[7]), .B(t7), .CIN(carry7), .COUT(carry8), .SUM(sum7));
      sky130_fd_sc_hd__and2_1 clear_7 (.A(sum7), .B(n0), .X(d[7]));
      sky130_fd_sc_hd__fa_1 add_8 (.A(acc[8]), .B(t8), .CIN(carry8), .COUT(carry9), .SUM(sum8));
      sky130_fd_sc_hd__and2_1 clear_8 (.A(sum8), .B(n0), .X(d[8]));
      sky130_fd_sc_hd__fa_1 add_9 (.A(acc[9]), .B(t9), .CIN(carry9), .COUT(carry10), .SUM(sum9));
      sky130_fd_sc_hd__and2_1 clear_9 (.A(sum9), .B(n0), .X(d[9]));
      sky130_fd_sc_hd__fa_1 add_10 (.A(acc[10]), .B(n11), .CIN(carry10), .COUT(carry11), .SUM(sum10));
      sky130_fd_sc_hd__and2_1 clear_10 (.A(sum10), .B(n0), .X(d[10]));
      sky130_fd_sc_hd__fa_1 add_11 (.A(acc[11]), .B(n11), .CIN(carry11), .COUT(carry12), .SUM(sum11));
      sky130_fd_sc_hd__and2_1 clear_11 (.A(sum11), .B(n0), .X(d[11]));
      sky130_fd_sc_hd__fa_1 add_12 (.A(acc[12]), .B(n11), .CIN(carry12), .COUT(carry13), .SUM(sum12));
      sky130_fd_sc_hd__and2_1 clear_12 (.A(sum12), .B(n0), .X(d[12]));
      sky130_fd_sc_hd__fa_1 add_13 (.A(acc[13]), .B(n11), .CIN(carry13), .COUT(carry14), .SUM(sum13));
      sky130_fd_sc_hd__and2_1 clear_13 (.A(sum13), .B(n0), .X(d[13]));
      sky130_fd_sc_hd__fa_1 add_14 (.A(acc[14]), .B(n11), .CIN(carry14), .COUT(carry15), .SUM(sum14));
      sky130_fd_sc_hd__and2_1 clear_14 (.A(sum14), .B(n0), .X(d[14]));
      sky130_fd_sc_hd__fa_1 add_15 (.A(acc[15]), .B(n11), .CIN(carry15), .COUT(carry16), .SUM(sum15));
      sky130_fd_sc_hd__and2_1 clear_15 (.A(sum15), .B(n0), .X(d[15]));
    end else begin : g_rtl
`else
    if (1) begin : g_rtl
`endif
      wire s1 = ~code[1] &  code[0], s2 = code[1] & ~code[0], s4 = code[1] & code[0];
      wire neg = (code[1] | code[0]) & (code[2] ^ d_sign);
      wire [DB+1:0] m = ({DB+2{s1}} & {2'b00, d_mag}) | ({DB+2{s2}} & {1'b0, d_mag, 1'b0}) | ({DB+2{s4}} & {d_mag, 2'b00});
      wire [AW-1:0] t = {{(AW-DB-2){1'b0}}, m} ^ {AW{neg}};
      assign d = reset ? {AW{1'b0}} : acc + t + {{(AW-1){1'b0}}, neg};
    end
  endgenerate
endmodule

// one persistent PoT neuron: acc += (+-)(mag << {0,1,2}) or nothing
(* keep_hierarchy *)
module neat_fb_nrn #(parameter integer AW = 16, parameter integer DB = 8) (
  input  wire                 clk,      // gated: pulses only in add cycles of this layer
  input  wire                 reset,
  input  wire [2:0]           code,     // {sign, mag}: mag 0 -> 0, 1 -> x1, 2 -> x2, 3 -> x4
  input  wire                 d_sign,
  input  wire [DB-1:0]        d_mag,
  output reg  [AW-1:0]        acc       // two's complement; declared unsigned: this module is kept in the netlist, and
                                        // the timing tool's netlist reader does not accept signed ports
);
  wire [AW-1:0] d;
  neat_fb_nrn_cone #(.AW(AW), .DB(DB)) u_c (.acc(acc), .code(code), .d_sign(d_sign), .d_mag(d_mag), .reset(reset), .d(d));
  always @(posedge clk) acc <= d;
endmodule

// The ten most significant bits of eight accumulators share a depth-2 clock gate on core_clk.
// When d_mag < 16 the magnitude of every increment is at most 60.
// Each upper part therefore changes by at most one modulo 1024, so a
// change always toggles bit 6. Large deltas and reset clock every part.
module neat_fb_accumulators #(parameter integer N = 96, AW = 16, DB = 8, GROUP = 8) (
  input wire clk,
  input wire low_clk,
  input wire rq,
  input wire reset,
  input wire [3*N-1:0] code,
  input wire d_sign,
  input wire [DB-1:0] d_mag,
  output wire [AW*N-1:0] acc
);
  genvar i, g, k;
  generate
    if (AW == 16 && DB == 8) begin : g_split
      wire [16*N-1:0] next_acc;
      wire [N-1:0] crossing;
      wire force_upper = reset | (|d_mag[7:4]);
      for (i = 0; i < N; i = i + 1) begin : g_low
        reg [5:0] low;
        neat_fb_nrn_cone #(.AW(16), .DB(8)) u_c (.acc(acc[16*i +: 16]), .code(code[3*i +: 3]),
          .d_sign(d_sign), .d_mag(d_mag), .reset(reset), .d(next_acc[16*i +: 16]));
        assign crossing[i] = acc[16*i+6] ^ next_acc[16*i+6];
        always @(posedge low_clk) low <= next_acc[16*i +: 6];
        assign acc[16*i +: 6] = low;
      end
      for (g = 0; g < (N + GROUP - 1) / GROUP; g = g + 1) begin : g_group
        localparam integer FIRST = GROUP*g, WIDTH = ((N - FIRST) < GROUP) ? (N - FIRST) : GROUP;
        wire upper_clk;
        wire enable_upper = reset | (rq & (force_upper | (|crossing[FIRST +: WIDTH])));
        `NEAT_FB_ICG(u_icg_upper, clk, enable_upper, upper_clk)
        for (k = FIRST; k < FIRST + WIDTH; k = k + 1) begin : g_high
          reg [9:0] high;
          always @(posedge upper_clk) high <= next_acc[16*k+6 +: 10];
          assign acc[16*k+6 +: 10] = high;
        end
      end
    end else begin : g_shared
      for (i = 0; i < N; i = i + 1) begin : g_elem
        neat_fb_nrn #(.AW(AW), .DB(DB)) u_n (.clk(low_clk), .reset(reset), .code(code[3*i +: 3]),
          .d_sign(d_sign), .d_mag(d_mag), .acc(acc[AW*i +: AW]));
      end
    end
  endgenerate
endmodule

// Four projection channels share the same signed filter arithmetic.
// Each owns its five running sums and four output bytes. Each sum is
// advanced once per bin behind a depth-2 clock gate on core_clk.
(* keep_hierarchy *)
module neat_fb_quad #(
  parameter integer AIB = 13, SB = 16, XS = 8, FB = 8,
  parameter integer K0 = 3, K1 = 4, K2 = 5, K3 = 6, K4 = 8,
  parameter integer Q0 = 8, Q1 = 7, Q2 = 7, Q3 = 6
)(
  input  wire clk,
  input  wire filt,
  input  wire reset,
  input  wire [1:0] slot,
  input  wire [4*AIB-1:0] drive,
  output wire [16*FB-1:0] features
);
  localparam integer BITS = 5*SB + K0 + K1 + K2 + K3 + K4;
  wire [BITS-1:0] history [0:3];
  wire signed [SB+K0-1:0] z0;
  wire signed [SB+K1-1:0] z1;
  wire signed [SB+K2-1:0] z2;
  wire signed [SB+K3-1:0] z3;
  wire signed [SB+K4-1:0] z4;
  assign {z4,z3,z2,z1,z0} = history[slot];
  wire [AIB-1:0] x = drive[AIB*slot +: AIB];
  wire signed [SB+K4-1:0] X = $signed(x) <<< XS;
  wire signed [SB-1:0] s0 = z0[SB+K0-1:K0], s1 = z1[SB+K1-1:K1], s2 = z2[SB+K2-1:K2], s3 = z3[SB+K3-1:K3],
                       s4 = z4[SB+K4-1:K4];
  // The low carry of the first stage supplies the +1 for two's-complement
  // subtraction. All sums retain the original modular width. The input
  // projection has XS trailing zeros in stages zero and four.
`ifdef NEAT_SYNTH
  localparam B_ZERO = 1'b0, B_ONE = 1'b1;
  genvar b;
  generate
  wire signed [SB+K0-1:0] n0;
  if (B_ONE) begin : step0
    localparam integer W = SB + K0;
    wire signed [W-1:0] drive_term = X;
    wire signed [W-1:0] decay = s0;
    wire [W-1:0] inverted = ~decay;
    wire [W-1:0] p;
    wire [W:0] c, r;
    assign c[0] = B_ONE;
    assign r[0] = B_ZERO;
    for (b = 0; b < W; b = b + 1) begin : g_bit
      if (b < XS) begin : g_zero
        sky130_fd_sc_hd__ha_1 u_half (.A(z0[b]), .B(inverted[b]), .SUM(p[b]), .COUT(c[b+1]));
      end else begin : g_add
        sky130_fd_sc_hd__fa_1 u_sum (.A(z0[b]), .B(inverted[b]), .CIN(drive_term[b]),
          .SUM(p[b]), .COUT(c[b+1]));
      end
      sky130_fd_sc_hd__fa_1 u_carry (.A(p[b]), .B(c[b]), .CIN(r[b]), .SUM(n0[b]), .COUT(r[b+1]));
    end
  end
  wire signed [SB+K1-1:0] n1;
  if (B_ONE) begin : step1
    localparam integer W = SB + K1;
    wire signed [W-1:0] drive_term = $signed(n0[SB+K0-1:K0]);
    wire signed [W-1:0] decay = s1;
    wire [W-1:0] inverted = ~decay;
    wire [W-1:0] p;
    wire [W:0] c, r;
    assign c[0] = B_ONE;
    assign r[0] = B_ZERO;
    for (b = 0; b < W; b = b + 1) begin : g_bit
      sky130_fd_sc_hd__fa_1 u_sum (.A(z1[b]), .B(inverted[b]), .CIN(drive_term[b]),
          .SUM(p[b]), .COUT(c[b+1]));
      sky130_fd_sc_hd__fa_1 u_carry (.A(p[b]), .B(c[b]), .CIN(r[b]), .SUM(n1[b]), .COUT(r[b+1]));
    end
  end
  wire signed [SB+K2-1:0] n2;
  if (B_ONE) begin : step2
    localparam integer W = SB + K2;
    wire signed [W-1:0] drive_term = $signed(n1[SB+K1-1:K1]);
    wire signed [W-1:0] decay = s2;
    wire [W-1:0] inverted = ~decay;
    wire [W-1:0] p;
    wire [W:0] c, r;
    assign c[0] = B_ONE;
    assign r[0] = B_ZERO;
    for (b = 0; b < W; b = b + 1) begin : g_bit
      sky130_fd_sc_hd__fa_1 u_sum (.A(z2[b]), .B(inverted[b]), .CIN(drive_term[b]),
          .SUM(p[b]), .COUT(c[b+1]));
      sky130_fd_sc_hd__fa_1 u_carry (.A(p[b]), .B(c[b]), .CIN(r[b]), .SUM(n2[b]), .COUT(r[b+1]));
    end
  end
  wire signed [SB+K3-1:0] n3;
  if (B_ONE) begin : step3
    localparam integer W = SB + K3;
    wire signed [W-1:0] drive_term = $signed(n2[SB+K2-1:K2]);
    wire signed [W-1:0] decay = s3;
    wire [W-1:0] inverted = ~decay;
    wire [W-1:0] p;
    wire [W:0] c, r;
    assign c[0] = B_ONE;
    assign r[0] = B_ZERO;
    for (b = 0; b < W; b = b + 1) begin : g_bit
      sky130_fd_sc_hd__fa_1 u_sum (.A(z3[b]), .B(inverted[b]), .CIN(drive_term[b]),
          .SUM(p[b]), .COUT(c[b+1]));
      sky130_fd_sc_hd__fa_1 u_carry (.A(p[b]), .B(c[b]), .CIN(r[b]), .SUM(n3[b]), .COUT(r[b+1]));
    end
  end
  wire signed [SB+K4-1:0] n4;
  if (B_ONE) begin : step4
    localparam integer W = SB + K4;
    wire signed [W-1:0] drive_term = X;
    wire signed [W-1:0] decay = s4;
    wire [W-1:0] inverted = ~decay;
    wire [W-1:0] p;
    wire [W:0] c, r;
    assign c[0] = B_ONE;
    assign r[0] = B_ZERO;
    for (b = 0; b < W; b = b + 1) begin : g_bit
      if (b < XS) begin : g_zero
        sky130_fd_sc_hd__ha_1 u_half (.A(z4[b]), .B(inverted[b]), .SUM(p[b]), .COUT(c[b+1]));
      end else begin : g_add
        sky130_fd_sc_hd__fa_1 u_sum (.A(z4[b]), .B(inverted[b]), .CIN(drive_term[b]),
          .SUM(p[b]), .COUT(c[b+1]));
      end
      sky130_fd_sc_hd__fa_1 u_carry (.A(p[b]), .B(c[b]), .CIN(r[b]), .SUM(n4[b]), .COUT(r[b+1]));
    end
  end
  endgenerate
`else
  wire signed [SB+K0-1:0] n0 = z0 + X  - s0;
  wire signed [SB+K1-1:0] n1 = z1 + $signed(n0[SB+K0-1:K0]) - s1;
  wire signed [SB+K2-1:0] n2 = z2 + $signed(n1[SB+K1-1:K1]) - s2;
  wire signed [SB+K3-1:0] n3 = z3 + $signed(n2[SB+K2-1:K2]) - s3;
  wire signed [SB+K4-1:0] n4 = z4 + X  - s4;
`endif
  function automatic [FB-1:0] q8;                     // sat_FB((s + 2^(m-1)) >>> m)
    input signed [SB-1:0] s; input integer m;
    reg signed [31:0] t;
    begin
      t = (s + (1 <<< (m - 1))) >>> m;
      if (t > (1 <<< (FB - 1)) - 1) q8 = (1 <<< (FB - 1)) - 1;
      else if (t < -(1 <<< (FB - 1))) q8 = -(1 <<< (FB - 1));
      else q8 = t[FB-1:0];
    end
  endfunction
  wire [4*FB-1:0] next_features = {
    q8($signed(n4[SB+K4-1:K4]), XS - 8 + Q3),
    q8($signed(n3[SB+K3-1:K3]), XS - 8 + Q2),
    q8($signed(n1[SB+K1-1:K1]), XS - 8 + Q1),
    q8($signed(n0[SB+K0-1:K0]), XS - 8 + Q0)};
  genvar i;
  generate for (i=0; i<4; i=i+1) begin : g_state
    wire save_clk;
    `NEAT_FB_ICG(u_icg_save, clk, reset | (filt & (slot == i)), save_clk)
    reg [BITS-1:0] state_q;
    reg [4*FB-1:0] features_q;
    always @(posedge save_clk) begin
      state_q <= reset ? {BITS{1'b0}} : {n4,n3,n2,n1,n0};
      features_q <= reset ? {4*FB{1'b0}} : next_features;
    end
    assign history[i] = state_q;
    assign features[4*FB*i +: 4*FB] = features_q;
  end endgenerate
endmodule

module neat_fb #(
  parameter integer BANK_B = 0,
  parameter integer NIN = 96, P = 20, H1 = `NEAT_FB_H1, H2 = `NEAT_FB_H2,
  parameter integer WB = 4,                           // bits of a weight of the input matrix
  parameter integer AIB = 13, SB = 16, XS = 8, FB = 8,
  parameter integer AW1 = 16, AW2 = 16, HS = 4, HB = 7,
  parameter integer UB = 24,
`ifdef NEAT_FB_4TAP
  parameter integer NTAPS = 4,
`else
  parameter integer NTAPS = 3,
`endif
  parameter integer K0 = 3, K1 = 4, K2 = 5, K3 = 6, K4 = 8,
  parameter integer DB0 = `NEAT_FB_DB0, DB1 = `NEAT_FB_DB1,   // dead-bands of the feature blocks G0, G1, G3, LP:
  parameter integer DB2 = `NEAT_FB_DB2, DB3 = `NEAT_FB_DB3    // the smallest change of a feature that is sent to layer 1
)(
  input  wire        clk,
  input  wire        reset,       // synchronous, active high
  input  wire        cfg_valid,
  output wire        cfg_ready,
  input  wire [15:0] cfg_addr,
  input  wire [31:0] cfg_data,
  input  wire        ev_valid,
  input  wire        ev_ok,       // the other part of the decoder is ready for the event too
  output wire        ev_ready,
  input  wire [6:0]  ev_ch,       // 0..95
  input  wire        tick,        // one-cycle pulse after the last event of the bin
  output wire        out_valid,   // one cycle per bin when the final dot products are available
  output wire [2*NTAPS*UB-1:0] dots, // low to high: u0x, u0y, [u2x, u2y,] u3x, u3y, u5x, u5y
  output wire        clk_req      // 0: the clock may be stopped
);
  localparam integer F = 4 * P;                       // features
  localparam integer NOUT = 2 * NTAPS;                // read-out dot products (6 for 3-tap, 8 for 4-tap)
  localparam integer ROW_BITS = 8 * NOUT;             // read-out bits per H2 neuron (48 or 64)
  localparam integer NA1 = (F + 15) / 16, NA2 = (H1 + 15) / 16, NAI = (NIN + 15) / 16;
  localparam integer WPR = (P * WB + 31) / 32;        // configuration words per row of the input matrix
  localparam integer NWI = NIN * WPR;                 // words of the input matrix
  localparam integer NRO = (ROW_BITS * H2 + 31) / 32; // words of the read-out bytes
  localparam integer NCW = NWI + NRO;
  localparam [2:0] F_IDLE = 0, F_FILT = 1, F_LD1 = 2, F_RUN1 = 3, F_CM1 = 4, F_RUN2 = 5, F_CM2 = 6, F_RUN3 = 7;
  reg  [2:0] st;                                      // written on core_clk
  reg        f_out;                                   // the output cycle (commit of h2)
  reg        rq_in, rq1, rq2, rq3;                    // a row / product is added at the next edge

  // ------------------------------------------------ always-on domain (clk), as in rtl/neat_snn.v
  reg        en_r, tick_r;                            // the two registers on the ungated clock
  wire       en_q, tick_q;                            // the same a few ns later (hold, rtl/neat_hold.v)
  neat_hold u_h_en   (.a(en_r),   .y(en_q));
  neat_hold u_h_tick (.a(tick_r), .y(tick_q));
  wire       idle      = (st == F_IDLE) & ~f_out;
  wire       tick_now  = tick | tick_q;
  wire       start     = idle & tick_now;             // the core takes the tick at this clock edge, if it is clocked
  wire       tick_take = start & en_q;
  wire       en_d = reset | ev_valid | tick | tick_q | ~idle | rq_in;
  always @(posedge clk) begin
    en_r <= en_d;
    if (reset) tick_r <= 1'b0;
    else if (tick_take) tick_r <= 1'b0;
    else if (tick) tick_r <= 1'b1;                    // the tick is latched until the core is clocked
  end
  assign clk_req = en_d | en_q;
  wire core_clk;
  `NEAT_FB_ICG(u_icg_core, clk, en_q, core_clk)

  // Hold shields for primary-input / depth-0 -> depth-1/2 and depth-1 (core_clk) -> depth-2 (leaf_clk) crossings
  localparam integer NH4 = 4, NH8 = 8, CAW = 10, NEVCH = 7, ZERO = 0;
  wire       rst_q;
  wire [6:0] ev_ch_q;
  neat_hold u_h_rst (.a(reset), .y(rst_q));
  wire [2:0] st_dly;
  wire       f_out_dly, rq_in_dly, rq1_dly, rq2_dly, rq3_dly;
  neat_hold #(.N(NH4)) u_h_st0  (.a(st[0]), .y(st_dly[0]));
  neat_hold #(.N(NH4)) u_h_st1  (.a(st[1]), .y(st_dly[1]));
  neat_hold #(.N(NH4)) u_h_st2  (.a(st[2]), .y(st_dly[2]));
  neat_hold #(.N(NH4)) u_h_fout (.a(f_out), .y(f_out_dly));
  neat_hold #(.N(NH4)) u_h_rqin (.a(rq_in), .y(rq_in_dly));
  neat_hold #(.N(NH4)) u_h_rq1  (.a(rq1),   .y(rq1_dly));
  neat_hold #(.N(NH4)) u_h_rq2  (.a(rq2),   .y(rq2_dly));
  neat_hold #(.N(NH4)) u_h_rq3  (.a(rq3),   .y(rq3_dly));

  // ------------------------------------------------ configuration: 2-level wr_clk subtree + decoupled N=8 shields
  // One root gate u_icg_wr clocks the 160-bit staging shift register stg (depth 1) and all depth-2 row-pair / read-out
  // plain dfxtp_1 bank ICGs, remaining completely quiet (0 toggles) during inference. Source-side neat_hold #(.N(8))
  // shields cfg_data[31:0], cfg_addr[9:0], and all 160 exported stg bits while internal stg shift feedback stays crisp.
  localparam integer WW    = 32;
  localparam integer STG_W = (2 * WPR - 1 > 3) ? (2 * WPR - 1) : 3;
  localparam integer NPAIR = NIN / 2;
  localparam integer LO0   = WW * (STG_W + 1 - 2 * WPR);
  localparam integer LO1   = WW * (STG_W + 1 - WPR);
  localparam integer NRO_Q = NRO / 4;
  localparam integer NRO_R = NRO % 4;
  localparam integer LORO4 = WW * (STG_W - 3);
  assign cfg_ready = 1'b1;
  wire wr_clk;
  `NEAT_FB_ICG(u_icg_wr, clk, cfg_valid, wr_clk)
  wire [31:0] cfg_data_dly;
  wire [9:0]  cfg_addr_dly;
  reg [WW*STG_W-1:0] stg;
  always @(posedge wr_clk) stg <= {cfg_data_dly, stg[WW*STG_W-1:WW]};
  wire [WW*STG_W-1:0] stg_dly;
  genvar ga;
  generate
    for (ga = 0; ga < WW * STG_W; ga = ga + 1) begin : g_stg_hold
      neat_hold #(.N(NH8)) u_h_stg (.a(stg[ga]), .y(stg_dly[ga]));
      if (ga < WW) begin : g_cd_hold
        neat_hold #(.N(NH8)) u_h_cd (.a(cfg_data[ga]), .y(cfg_data_dly[ga]));
      end
      if (ga < CAW) begin : g_ca_hold
        neat_hold #(.N(NH8)) u_h_ca (.a(cfg_addr[ga]), .y(cfg_addr_dly[ga]));
      end
      if (ga < NEVCH) begin : g_evch_hold
        neat_hold u_h_evch (.a(ev_ch[ga]), .y(ev_ch_q[ga]));
      end
    end
  endgenerate
  wire [WW*(STG_W+1)-1:0] stg_full = {cfg_data_dly, stg_dly};
  wire [P*WB-1:0] row_q [0:127];                      // rows NIN to 127 do not exist and read as zero
  generate
    for (ga = 0; ga < NPAIR; ga = ga + 1) begin : g_row_pair
      wire rp_clk;
      `NEAT_FB_ICG(u_icg_rp, wr_clk, (cfg_addr_dly == 2 * WPR * ga + 2 * WPR - 1), rp_clk)
      reg [2*P*WB-1:0] rq;
      always @(posedge rp_clk) rq <= {stg_full[LO1 +: P*WB], stg_full[LO0 +: P*WB]};
      assign row_q[2*ga]     = rq[0    +: P*WB];
      assign row_q[2*ga + 1] = rq[P*WB +: P*WB];
    end
    if (NIN % 2 != 0) begin : g_row_odd
      wire rodd_clk;
      `NEAT_FB_ICG(u_icg_rodd, wr_clk, (cfg_addr_dly == NWI - 1), rodd_clk)
      reg [P*WB-1:0] rq;
      always @(posedge rodd_clk) rq <= stg_full[LO1 +: P*WB];
      assign row_q[NIN - 1] = rq;
    end
    for (ga = NIN; ga < 128; ga = ga + 1) begin : g_row_zero
      assign row_q[ga] = {(P*WB){1'b0}};
    end
  endgenerate
  wire [WW*NRO-1:0] cfg_ro;
  generate
    for (ga = 0; ga < NRO_Q; ga = ga + 1) begin : g_ro_quad
      wire ro_clk;
      `NEAT_FB_ICG(u_icg_ro, wr_clk, (cfg_addr_dly == NWI + 4 * ga + 3), ro_clk)
      reg [4*WW-1:0] wq;
      always @(posedge ro_clk) wq <= stg_full[LORO4 +: 4*WW];
      assign cfg_ro[4*WW*ga +: 4*WW] = wq;
    end
    if (NRO_R > 0) begin : g_ro_rem
      localparam integer LOROR = WW * (STG_W + 1 - NRO_R);
      wire ro_rem_clk;
      `NEAT_FB_ICG(u_icg_ro_rem, wr_clk, (cfg_addr_dly == NCW - 1), ro_rem_clk)
      reg [WW*NRO_R-1:0] wq;
      always @(posedge ro_rem_clk) wq <= stg_full[LOROR +: WW*NRO_R];
      assign cfg_ro[4*WW*NRO_Q +: WW*NRO_R] = wq;
    end
  endgenerate
  wire [H2*ROW_BITS-1:0] ro_w = cfg_ro[0 +: H2*ROW_BITS];

  // ------------------------------------------------ input projection: 20 sums, the session's 4-bit weights
  // The event's channel is registered and selects the stored row through a multiplexer, as in our second entry.
  // After reset, and for a channel above 95, the selected row is one of the empty ones.
  assign ev_ready = idle & en_q & ~tick_q;
  wire   ev_take  = ev_valid & ev_ready & ev_ok;      // an event is accepted at this edge
  wire   ev_take_q;
  neat_hold u_h_ev_take (.a(ev_take), .y(ev_take_q));
  reg  [6:0] ch_q;
  wire c_in_clk, a_in_clk;
  `NEAT_FB_ICG(u_icg_cin, core_clk, rst_q | ev_take_q, c_in_clk)
  always @(posedge c_in_clk) ch_q <= rst_q ? 7'd127 : ev_ch_q;
  wire [P*WB-1:0] w_in = row_q[ch_q];
  reg [1:0] slot;
  wire filt_c = (st == F_FILT);
  wire last_slot_c = filt_c & (&slot);
  wire filt = (st_dly == F_FILT);
  wire last_slot = filt & (&slot);
  `NEAT_FB_ICG(u_icg_ain, core_clk, rst_q | rq_in_dly | last_slot, a_in_clk)
  wire [AIB*P-1:0] x_iso;                             // operand isolation: the filter sees the sums only in F_FILT
  genvar gc;
  generate for (gc = 0; gc < P; gc = gc + 1) begin : g_in
    reg [AIB-1:0] a;
    always @(posedge a_in_clk)
      a <= (rst_q | filt) ? {AIB{1'b0}} : a + {{(AIB-WB){w_in[WB*gc+WB-1]}}, w_in[WB*gc +: WB]};
    assign x_iso[AIB*gc +: AIB] = a & {AIB{filt}};
  end endgenerate
  // Five parallel lanes update four successive projections each.
  wire f_clk;
  `NEAT_FB_ICG(u_icg_f, core_clk, rst_q | filt, f_clk)
  always @(posedge f_clk) slot <= rst_q ? 2'd0 : slot + 2'd1;
  wire [FB*F-1:0] fq;
  genvar row, tap;
  generate for (gc=0; gc<P/4; gc=gc+1) begin : g_fch
    wire [16*FB-1:0] values;
    neat_fb_quad #(
      .AIB(AIB), .SB(SB), .XS(XS), .FB(FB),
      .K0(K0), .K1(K1), .K2(K2), .K3(K3), .K4(K4)
    ) u_quad (
      .clk(core_clk), .filt(filt), .reset(rst_q), .slot(slot),
      .drive(x_iso[4*AIB*gc +: 4*AIB]), .features(values));
    for (row=0; row<4; row=row+1) begin : g_row
      for (tap=0; tap<4; tap=tap+1) begin : g_feature
        assign fq[FB*(tap*P+4*gc+row) +: FB] = values[FB*(4*row+tap) +: FB];
      end
    end
  end endgenerate
  // the last sent features (what L1 holds): committed once per bin, in F_CM1.
  // Ours: a dead-band per feature block (DB0..DB3, in the order G0, G1, G3, LP). A feature of a block with dead-band
  // n > 1 is sent only when it differs from the last sent value by n or more, and only then is the sent value
  // replaced; with n = 1 every change is sent, as in smallwave's circuit. nz_f does not change between F_LD1, where the
  // pending mask takes it, and F_CM1, where ft takes the sent features: fq and ft are both constant in between.
  wire [FB*F-1:0] ft;
  wire [FB*F-1:0] ft_d;
  wire [F-1:0] nz_f;
  neat_fb_snapshot #(.N(F), .BITS(FB)) u_ft_snapshot (
    .clk(core_clk), .reset(rst_q), .commit(st_dly == F_CM1), .changed(nz_f), .value(ft_d), .snapshot(ft));
  genvar gj;
  generate for (gj = 0; gj < F; gj = gj + 1) begin : g_nzf
    localparam integer DBN = (gj < P) ? DB0 : (gj < 2 * P) ? DB1 : (gj < 3 * P) ? DB2 : DB3;
    if (DBN > 1) begin : g_db
      wire signed [FB:0] dj = $signed({fq[FB*gj+FB-1], fq[FB*gj +: FB]}) - $signed({ft[FB*gj+FB-1], ft[FB*gj +: FB]});
      assign nz_f[gj] = (dj >= DBN) | (dj <= -DBN);
      assign ft_d[FB*gj +: FB] = nz_f[gj] ? fq[FB*gj +: FB] : ft[FB*gj +: FB];
    end else begin : g_all
      assign nz_f[gj] = (fq[FB*gj +: FB] != ft[FB*gj +: FB]);
      assign ft_d[FB*gj +: FB] = fq[FB*gj +: FB];
    end
  end endgenerate

  // ------------------------------------------------ shared pending mask, lowest first (6 blocks of 16, gated)
  localparam integer NP = (H1 > F ? H1 : F);
  localparam integer NPB = (NP + 15) / 16;
  reg  [NP-1:0] pend;
  wire [NP-1:0] grant = pend & (~pend + 1'b1);
  wire          any   = |pend;
  wire run1_c = (st == F_RUN1), run2_c = (st == F_RUN2), run3_c = (st == F_RUN3);
  wire run1 = (st_dly == F_RUN1), run2 = (st_dly == F_RUN2), run3 = (st_dly == F_RUN3);
  wire take = (run1 | run2 | run3) & any;
  wire [H1-1:0] nz_h1;
  wire [H2-1:0] nz_h2;
  wire [NP-1:0] pend_ld = (st_dly == F_LD1) ? {{(NP-F){1'b0}}, nz_f} : (st_dly == F_CM1) ? {{(NP-H1){1'b0}}, nz_h1} :
                                                                         {{(NP-H2){1'b0}}, nz_h2};
  wire ld = (st_dly == F_LD1) | (st_dly == F_CM1) | (st_dly == F_CM2);
  genvar gp;
  generate for (gp = 0; gp < NPB; gp = gp + 1) begin : g_pend
    localparam integer LO = 16 * gp, W = (NP - LO < 16) ? NP - LO : 16;
    wire p_clk;
    `NEAT_FB_ICG(u_icg_p, core_clk, rst_q | ld | (take & (|grant[LO +: W])), p_clk)
    always @(posedge p_clk) pend[LO +: W] <= rst_q ? {W{1'b0}} : ld ? pend_ld[LO +: W] : (pend[LO +: W] & ~grant[LO +: W]);
  end endgenerate

  // ------------------------------------------------ L1: row = changed feature j, delta = f[j] - ft[j]
  wire [F-1:0] g1 = grant[F-1:0] & {F{run1}};         // isolated grant
  reg  [FB-1:0] sf, st_;
  integer i;
  always @* begin
    sf = {FB{1'b0}}; st_ = {FB{1'b0}};
    for (i = 0; i < F; i = i + 1) begin
      sf  = sf  | (fq[FB*i +: FB] & {FB{g1[i]}});
      st_ = st_ | (ft[FB*i +: FB] & {FB{g1[i]}});
    end
  end
  wire signed [FB:0] dd1 = $signed({sf[FB-1], sf}) - $signed({st_[FB-1], st_});
  // L2: row = changed h1 neuron k, delta = h1[k] - h1o[k] (h1 in 0..127)
  wire [H1-1:0] g2 = grant[H1-1:0] & {H1{run2}};
  wire [HB*H1-1:0] h1, h1o_w;
  reg  [HB-1:0] sh, sho;
  always @* begin
    sh = {HB{1'b0}}; sho = {HB{1'b0}};
    for (i = 0; i < H1; i = i + 1) begin
      sh  = sh  | (h1[HB*i +: HB]    & {HB{g2[i]}});
      sho = sho | (h1o_w[HB*i +: HB] & {HB{g2[i]}});
    end
  end
  wire signed [HB:0] dd2 = $signed({1'b0, sh}) - $signed({1'b0, sho});
  // registered one-hot row codes and the broadcast change (sign, magnitude), one register set per layer
  reg  [NA1-1:0] ra1; reg [15:0] rb1; reg ds1; reg [FB-1:0] dm1;
  reg  [NA2-1:0] ra2; reg [15:0] rb2; reg ds2; reg [FB-1:0] dm2;
  reg  [NA1-1:0] ra1_d; reg [15:0] rb1_d; reg [NA2-1:0] ra2_d; reg [15:0] rb2_d;
  always @* begin
    ra1_d = ZERO; rb1_d = ZERO; ra2_d = ZERO; rb2_d = ZERO;
    for (i = 0; i < F; i = i + 1)  if (g1[i]) begin ra1_d[i / 16] = 1'b1; rb1_d[i % 16] = 1'b1; end
    for (i = 0; i < H1; i = i + 1) if (g2[i]) begin ra2_d[i / 16] = 1'b1; rb2_d[i % 16] = 1'b1; end
  end
  wire r1_clk, r2_clk;
  `NEAT_FB_ICG(u_icg_r1, core_clk, rst_q | (run1 & any), r1_clk)
  `NEAT_FB_ICG(u_icg_r2, core_clk, rst_q | (run2 & any), r2_clk)
  always @(posedge r1_clk) begin
    ra1 <= rst_q ? ZERO : ra1_d; rb1 <= rst_q ? ZERO : rb1_d;
    ds1 <= rst_q ? 1'b0 : dd1[FB]; dm1 <= rst_q ? ZERO : (dd1[FB] ? -dd1[FB-1:0] : dd1[FB-1:0]);
  end
  always @(posedge r2_clk) begin
    ra2 <= rst_q ? ZERO : ra2_d; rb2 <= rst_q ? ZERO : rb2_d;
    ds2 <= rst_q ? 1'b0 : dd2[HB]; dm2 <= rst_q ? ZERO : {{(FB-HB){1'b0}}, (dd2[HB] ? -dd2[HB-1:0] : dd2[HB-1:0])};
  end
  wire [3*H1-1:0] code1;
  wire [3*H2-1:0] code2;
  generate if (BANK_B) begin : g_rom_b
    neat_fb2_rom_l1 u_r1 (.ra(ra1), .rb(rb1), .w(code1));
    neat_fb2_rom_l2 u_r2 (.ra(ra2), .rb(rb2), .w(code2));
  end else begin : g_rom_a
    neat_fb_rom_l1 u_r1 (.ra(ra1), .rb(rb1), .w(code1));
    neat_fb_rom_l2 u_r2 (.ra(ra2), .rb(rb2), .w(code2));
  end endgenerate
  wire m1_clk, m2_clk;
  `NEAT_FB_ICG(u_icg_m1, core_clk, rst_q | rq1_dly, m1_clk)
  wire [AW1*H1-1:0] acc1;
  neat_fb_accumulators #(.N(H1), .AW(AW1), .DB(FB)) u_acc1 (
    .clk(core_clk), .low_clk(m1_clk), .rq(rq1_dly), .reset(rst_q),
    .code(code1), .d_sign(ds1), .d_mag(dm1), .acc(acc1));
  `NEAT_FB_ICG(u_icg_m2, core_clk, rst_q | rq2_dly, m2_clk)
  wire [AW2*H2-1:0] acc2;
  neat_fb_accumulators #(.N(H2), .AW(AW2), .DB(FB)) u_acc2 (
    .clk(core_clk), .low_clk(m2_clk), .rq(rq2_dly), .reset(rst_q),
    .code(code2), .d_sign(ds2), .d_mag(dm2), .acc(acc2));
  // ReLU with operand isolation: the logic sees the sums only while the next layer reads them
  wire iso1 = (st_dly == F_CM1) | run2 | (st_dly == F_CM2);
  wire iso2 = (st_dly == F_CM2) | run3 | f_out_dly;
  function automatic [HB-1:0] relu;
    input signed [AW1-1:0] a;
    reg [AW1-1:0] t;
    begin
      t = a + (1 << (HS - 1));
      if (a[AW1-1]) relu = 0;
      else if (|(t[AW1-1:0] >> (HS + HB))) relu = {HB{1'b1}};
      else relu = t[HS +: HB];
    end
  endfunction
  // Round layer one directly to even steps before saturation.
  function automatic [HB-1:0] coarse_relu;
    input signed [AW1-1:0] a;
    reg [AW1-1:0] t;
    begin
      t = a + (1 << HS);
      if (a[AW1-1]) coarse_relu = 0;
      else if (|(t >> (HS+HB))) coarse_relu = {HB{1'b1}};
      else coarse_relu = {t[HS+1 +: HB-1], 1'b0};
    end
  endfunction
  neat_fb_snapshot #(.N(H1), .BITS(HB)) u_h1_snapshot (
    .clk(core_clk), .reset(rst_q), .commit(st_dly == F_CM2), .changed(nz_h1), .value(h1), .snapshot(h1o_w));
  genvar gk;
  generate for (gk = 0; gk < H1; gk = gk + 1) begin : g_l1
    wire signed [AW1-1:0] a = acc1[AW1*gk +: AW1];
    assign h1[HB*gk +: HB] = coarse_relu(a & {AW1{iso1}});
    assign nz_h1[gk] = (h1[HB*gk +: HB] != h1o_w[HB*gk +: HB]);
  end endgenerate
  wire [HB*H2-1:0] h2, h2o_w;
  neat_fb_snapshot #(.N(H2), .BITS(HB)) u_h2_snapshot (
    .clk(core_clk), .reset(rst_q), .commit(f_out_dly), .changed(nz_h2), .value(h2), .snapshot(h2o_w));
  generate for (gk = 0; gk < H2; gk = gk + 1) begin : g_l2
    wire signed [AW2-1:0] a = acc2[AW2*gk +: AW2];
    assign h2[HB*gk +: HB] = relu(a & {AW2{iso2}});
    assign nz_h2[gk] = (h2[HB*gk +: HB] != h2o_w[HB*gk +: HB]);
  end endgenerate

  // ------------------------------------------------ read-out: NTAPS taps x 2 axes, products of the changed h2
  wire [H2-1:0] g3 = grant[H2-1:0] & {H2{run3}};
  reg  [HB-1:0]       s3h, s3o;
  reg  [ROW_BITS-1:0] s3w;
  always @* begin
    s3h = ZERO; s3o = ZERO; s3w = ZERO;
    for (i = 0; i < H2; i = i + 1) begin
      s3h = s3h | (h2[HB*i +: HB]             & {HB{g3[i]}});
      s3o = s3o | (h2o_w[HB*i +: HB]          & {HB{g3[i]}});
      s3w = s3w | (ro_w[ROW_BITS*i +: ROW_BITS] & {ROW_BITS{g3[i]}});
    end
  end
  wire p_clk3, u_clk;
  `NEAT_FB_ICG(u_icg_p3, core_clk, rst_q | (run3 & any), p_clk3)
  reg signed [HB:0]  pd;                              // the change of the selected h2
  reg [ROW_BITS-1:0] pw;                              // its read-out weights
  always @(posedge p_clk3) begin
    pd <= rst_q ? ZERO : $signed({1'b0, s3h}) - $signed({1'b0, s3o});
    pw <= rst_q ? ZERO : s3w;
  end
  `NEAT_FB_ICG(u_icg_u, core_clk, rst_q | rq3_dly, u_clk)
  genvar gt;
  generate for (gt = 0; gt < NOUT; gt = gt + 1) begin : g_u
    wire signed [HB+8:0] pr = pd * $signed(pw[8*gt +: 8]);
    reg  signed [UB-1:0] ur;
    always @(posedge u_clk) ur <= rst_q ? {UB{1'b0}} : ur + {{(UB-HB-9){pr[HB+8]}}, pr};
    assign dots[UB*gt +: UB] = ur;
  end endgenerate

  // ------------------------------------------------ control (core_clk)
  always @(posedge core_clk) begin
    if (rst_q) begin
      st <= F_IDLE; f_out <= 1'b0; rq_in <= 1'b0; rq1 <= 1'b0; rq2 <= 1'b0; rq3 <= 1'b0;
    end else begin
      rq_in <= ev_take;
      rq1 <= run1_c & any; rq2 <= run2_c & any; rq3 <= run3_c & any;
      f_out <= 1'b0;
      case (st)
        F_IDLE: if (start) st <= F_FILT;              // the last event's row is added at this edge too
        F_FILT: if (last_slot_c) st <= F_LD1;
        F_LD1:  st <= F_RUN1;
        F_RUN1: if (!any) st <= F_CM1;                // the last row is added at this edge
        F_CM1:  st <= F_RUN2;                         // ft = f; pend = changed h1
        F_RUN2: if (!any) st <= F_CM2;
        F_CM2:  st <= F_RUN3;                         // h1o = h1; pend = changed h2
        F_RUN3: if (!any) begin st <= F_IDLE; f_out <= 1'b1; end   // the last product is added at this edge
        default: st <= F_IDLE;
      endcase
    end
  end
  assign out_valid = f_out;
endmodule

// The projection networks maintain separate dot products. Sum those signed values before updating their shared
// integrators so right shifts round only once. The controller commits once all branches have finished the bin.
module neat_fb_readout #(
  parameter integer UB = 24,
`ifdef NEAT_FB_4TAP
  parameter integer NTAPS = 4,
  parameter integer RK2 = `NEAT_FB_RK2,
  parameter integer S2 = `NEAT_FB_S2,
`else
  parameter integer NTAPS = 3,
`endif
  parameter integer RK3 = 3, RK5 = 5,
  parameter integer S0 = `NEAT_FB_S0, S3 = `NEAT_FB_S3, S5 = `NEAT_FB_S5,
  parameter integer HP = `NEAT_FB_KHP
)(
  input  wire                  clk,
  input  wire                  reset,
  input  wire                  commit,
  input  wire [2*NTAPS*UB-1:0] dots_a,
  input  wire [2*NTAPS*UB-1:0] dots_b,
  output wire                  out_valid,
  output wire [31:0]           out_x,
  output wire [31:0]           out_y,
  output wire                  clk_req
);
  // Two banks of 48 activations (0..127) with signed 8-bit coefficients produce dot products of magnitude
  // at most 1,560,576. The coupled dot products and 128-bin integrator fit in the existing head widths.
  localparam integer NOUT = 2 * NTAPS;
  localparam integer YB = UB + 5;
  wire signed [UB:0] u [0:NOUT-1];
  genvar gt;
  generate for (gt = 0; gt < NOUT; gt = gt + 1) begin : g_sum
    wire signed [UB-1:0] a = dots_a[UB*gt +: UB];
    wire signed [UB-1:0] b = dots_b[UB*gt +: UB];
    assign u[gt] = $signed({a[UB-1], a}) + $signed({b[UB-1], b});
  end endgenerate

  reg hp_pending, valid_q;
  always @(posedge clk) begin
    if (reset) begin hp_pending <= 1'b0; valid_q <= 1'b0; end
    else begin hp_pending <= commit; valid_q <= hp_pending; end
  end
  assign out_valid = valid_q;
  assign clk_req = commit | hp_pending | valid_q;

  // Guard depth-0 -> depth-1 ICG enable and reset crossings against fast-corner CTS skew.
  wire commit_q, hp_pending_q, rst_ro_q;
  neat_hold u_h_commit (.a(commit),     .y(commit_q));
  neat_hold u_h_hp     (.a(hp_pending), .y(hp_pending_q));
  neat_hold u_h_rst_ro (.a(reset),      .y(rst_ro_q));

  wire o_clk;
  `NEAT_FB_ICG(u_icg_o, clk, reset | commit_q, o_clk)
  localparam signed [YB-1:0] YZERO = {YB{1'b0}};
  localparam integer I3X = NOUT - 4, I3Y = NOUT - 3, I5X = NOUT - 2, I5Y = NOUT - 1;
  reg signed [YB-1:0] z3x, z3y, z5x, z5y;
  always @(posedge o_clk) begin
    if (rst_ro_q) begin z3x <= YZERO; z3y <= YZERO; z5x <= YZERO; z5y <= YZERO; end
    else begin
      z3x <= z3x - (z3x >>> RK3) + u[I3X]; z3y <= z3y - (z3y >>> RK3) + u[I3Y];
      z5x <= z5x - (z5x >>> RK5) + u[I5X]; z5y <= z5y - (z5y >>> RK5) + u[I5Y];
    end
  end
`ifdef NEAT_FB_4TAP
  reg signed [YB-1:0] z2x, z2y;
  always @(posedge o_clk) begin
    if (rst_ro_q) begin z2x <= YZERO; z2y <= YZERO; end
    else begin z2x <= z2x - (z2x >>> RK2) + u[2]; z2y <= z2y - (z2y >>> RK2) + u[3]; end
  end
  wire signed [YB-1:0] yx = (u[0] >>> S0) + (z2x >>> S2) + (z3x >>> S3) + (z5x >>> S5);
  wire signed [YB-1:0] yy = (u[1] >>> S0) + (z2y >>> S2) + (z3y >>> S3) + (z5y >>> S5);
`else
  wire signed [YB-1:0] yx = (u[0] >>> S0) + (z3x >>> S3) + (z5x >>> S5);
  wire signed [YB-1:0] yy = (u[1] >>> S0) + (z3y >>> S3) + (z5y >>> S5);
`endif

  // Output and mean are clocked once per bin, after the integrator update.
  wire o2_clk;
  `NEAT_FB_ICG(u_icg_o2, clk, reset | hp_pending_q, o2_clk)
  reg  signed [YB:0] ox, oy;
  generate if (HP > 0) begin : g_hp
    reg  signed [YB+HP-1:0] lpx, lpy;
    wire signed [YB+HP-1:0] mx = lpx >>> HP;
    wire signed [YB+HP-1:0] my = lpy >>> HP;
    wire signed [YB:0] hx = {yx[YB-1], yx} - mx[YB:0];
    wire signed [YB:0] hy = {yy[YB-1], yy} - my[YB:0];
    always @(posedge o2_clk) begin
      if (rst_ro_q) begin lpx <= {(YB+HP){1'b0}}; lpy <= {(YB+HP){1'b0}}; ox <= {(YB+1){1'b0}}; oy <= {(YB+1){1'b0}}; end
      else begin
        lpx <= lpx + {{(HP-1){hx[YB]}}, hx};
        lpy <= lpy + {{(HP-1){hy[YB]}}, hy};
        ox <= hx; oy <= hy;
      end
    end
  end else begin : g_nohp
    always @(posedge o2_clk) begin
      if (rst_ro_q) begin ox <= {(YB+1){1'b0}}; oy <= {(YB+1){1'b0}}; end
      else begin ox <= {yx[YB-1], yx}; oy <= {yy[YB-1], yy}; end
    end
  end endgenerate
  assign out_x = {{(31-YB){ox[YB]}}, ox};
  assign out_y = {{(31-YB){oy[YB]}}, oy};
endmodule

// At a commit, each clear mask bit means that value already equals the
// saved snapshot. Gate groups of eight such writes at the commit edge on core_clk (depth 2).
module neat_fb_snapshot #(parameter integer N = 4, parameter integer BITS = 8, parameter integer GROUP = 8) (
  input  wire              clk,
  input  wire              reset,
  input  wire              commit,
  input  wire [N-1:0]      changed,
  input  wire [N*BITS-1:0] value,
  output reg  [N*BITS-1:0] snapshot
);
  genvar group_id;
  generate for (group_id = 0; GROUP * group_id < N; group_id = group_id + 1) begin : g_snapshot
    localparam integer FIRST = GROUP * group_id;
    localparam integer WIDTH = (N - FIRST < GROUP) ? N - FIRST : GROUP;
    wire group_clk;
    `NEAT_FB_ICG(u_icg_snapshot, clk, reset | (commit & (|changed[FIRST +: WIDTH])), group_clk)
    always @(posedge group_clk)
      snapshot[BITS*FIRST +: BITS*WIDTH] <= reset ? {(BITS*WIDTH){1'b0}} : value[BITS*FIRST +: BITS*WIDTH];
  end endgenerate
endmodule
