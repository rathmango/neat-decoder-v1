// Modified for MASIHA_3-style 2-level clock hierarchy (only u_icg_core and u_icg_wr on root clk, depth-2 plain dfxtp_1 config banks on wr_clk, depth-2 active leaf ICGs on core_clk, strict max_depth == 2) with explicit neat_hold silicon shields on every depth-0->1/2 and depth-1->2 crossing (Apache-2.0).
// Modified by Hyper Grey from MASIHA's Apache-2.0 release for per-neuron bounds under the unique event protocol.
`timescale 1ns/1ps
`include "neat_config.vh"       // generated: NEAT_H, NEAT_V_BITS, NEAT_R, NEAT_HP, NEAT_GROUP;
                                //            NEAT_WB, NEAT_K1(j), NEAT_K2(r), NEAT_S2(r)
// The spiking part of the hybrid decoder (rtl/neat_decoder.v instantiates it beside the filter-bank part, rtl/neat_fb.v):
// the decoder of our first entry as a module of its own. Its weights (module neat_rom, one ROM column per neuron) are
// in the generated neat_weights.vh, which rtl/neat_decoder.v includes. Changes against the first entry: the module
// name, the input ev_ok (an event is taken only in a cycle in which the other part takes it too), and delay cells
// behind the two registers on the ungated clock (rtl/neat_hold.v).
//
// Event-driven recurrent integer SNN, 96 inputs -> H LIF neurons -> R leaky integrators
// per axis. Bit-exact with pipeline/snn_m2.py. Per bin, all adds saturating, in this order:
//   v[j] += W1[c][j]                 for every event c of the bin, as it arrives
//   v[j] += B[j]                     the bias row of the session (after the tick)
//   vl = v - (v >>> K1[j]);  s[j] = (vl >= THETA);  v[j] = s[j] ? 0 : vl
//   o[r][i] = o[r][i] - (o[r][i] >>> K2[r])                          for every read-out integrator r
//   for every firing neuron k, ascending:  o[r][i] += W2[r][k][i]  and  v[j] += Wr[k][j]
//   y[i] = sum over r of (o[r][i] >>> S2[r])
//   out[i] = y[i] - (lp[i] >>> HP);  lp[i] += out[i]                 (output high-pass, when HP > 0; else out = y)
//   out_x = out[0], out_y = out[1], sign-extended
//
// Storage. W1 (96 x H) and Wr (H x H) are shared by the sessions and hardwired in neat_rom. A weight row r (0..95 an
// input channel, 96 + k the recurrent row of neuron k) is selected by two one-hot codes, ra = r / 16 and rb = r % 16,
// which reach every neuron; each neuron has its own small ROM column (one module per neuron in neat_weights.vh) that
// forms the row lines it needs locally and ORs them into the bits of its weight. Only the selected row's lines switch,
// and everything behind the two codes is local to a neuron. Under NEAT_SYNTH a column is built from sky130 drive-1
// cells (pipeline/gen_rtl.py --rom cells): a NOR2 of the inverted codes per row line and a tree of NOR4 and NAND4 gates
// per weight bit; simulation reads the same columns as OR planes. With NEAT_GROUP < H the neurons form groups whose
// recurrent rows are zero outside the group (independently trained members): each group has its own codes and
// membrane clock gate, and a spike updates only its own group. The bias row B and the read-out weights W2 are per
// session, in flip-flops, written through the configuration port as 32-bit words: word a holds bias bytes 4a..4a+3
// for a < H/4; then, for every integrator r, H/2 words with the W2 weights of x and H/2 words with those of y, two
// weights of NEAT_WB bits per word (bits 0.. and bits 16..; the other bits of these words are not stored).
//
// Datapath. One adder per neuron does all three kinds of update: a weight row (the ROM's or the bias row's byte), and
// the leak (minus v >>> K1) with threshold and reset. It is the module neat_nrn of rtl/neat_neuron.v: the code in
// simulation, and under NEAT_SYNTH the same logic as a netlist of sky130 drive-1 cells, which each membrane bit reaches
// through one delay cell (hold, see the neurons below). There is no row register: the two row codes are registered
// (one-hot, so the ROM sees no decoding glitches, and zero between rows), the ROM is combinational behind them, and
// the membranes add in the cycle after the row was selected. After the leak cycle the spikes are served one per
// cycle, lowest neuron first: the cycle that selects a spike adds its W2 bytes to the outputs and registers its
// recurrent row line, the next cycle adds that row to the membranes. Cycles per bin: about 7 + 2 x events (the
// testbench offers an event every second cycle) + spikes.
//
// Clocking. Only two root clock gates connect directly to root clk: u_icg_core (inference) and u_icg_wr (config).
// Behind u_icg_core (depth 2): one gate per active neuron (pulses only in cycles that change its membrane), one
// for the row codes of each group, one per 16 neurons for the spike register (a spike cycle clocks only the block of
// the granted spike), one for the outputs and one for the high-pass. Behind u_icg_wr: one 7-word depth-1 staging
// register and depth-2 4-word bias banks and 8-word W2 banks of plain dfxtp_1 flip-flops, completely quiet in
// inference. Explicit neat_hold chains shield all cross-depth boundaries. Under synthesis (NEAT_SYNTH) the gates are
// the sky130 cell, in simulation neat_clkgate.
`ifndef NEAT_ICG
`ifdef NEAT_SYNTH
  `define NEAT_ICG(name, c, e, g) sky130_fd_sc_hd__dlclkp_1 name (.CLK(c), .GATE(e), .GCLK(g));
`else
  `define NEAT_ICG(name, c, e, g) neat_clkgate name (.clk(c), .en(e), .gclk(g));
`endif
`endif
module neat_snn #(
  parameter integer H      = `NEAT_H,       // hidden neurons (a multiple of 16)
  parameter integer V_BITS = `NEAT_V_BITS,  // membrane width
  parameter integer TH_LOG = 8,             // firing threshold 2^TH_LOG = 256
  parameter integer R      = `NEAT_R,       // read-out integrators per axis
  parameter integer HP     = `NEAT_HP,      // output high-pass shift (0: none)
  parameter integer G      = `NEAT_GROUP,   // neurons per group (one recurrent network)
  parameter integer WB     = `NEAT_WB,      // width of the read-out weights W2 (2..15)
  parameter integer UNIQUE_BIN_EVENTS = 0  // the caller guarantees one event per electrode per bin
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
  output wire        out_valid,   // one cycle per bin
  output wire [31:0] out_x,
  output wire [31:0] out_y,
  output wire        clk_req      // 0: the clock may be stopped
);
  // Each internal firing row is consumed once. The top-level challenge
  // interface supplies the corresponding uniqueness guarantee for electrodes.
`ifdef NEAT_V_HI_SAFE
  localparam [H-1:0] POS_CLAMP_SAFE =
      (UNIQUE_BIN_EVENTS && H == `NEAT_H && V_BITS == `NEAT_V_BITS && TH_LOG == 8) ? `NEAT_V_HI_SAFE : {H{1'b0}};
`else
  localparam [H-1:0] POS_CLAMP_SAFE = {H{1'b0}};
`endif
  localparam integer NW  = H / 4;                                 // configuration words of the bias row (bytes)
  localparam integer NWW = H / 2;                                 // configuration words of one W2 row (two weights each)
  localparam integer NW2 = 2 * R * NWW;                           // configuration words of all W2 rows
  localparam integer NCW = NW + NW2;                              // configuration words in all
  localparam integer NG = (H + G - 1) / G;                        // groups
  localparam [2:0] S_IDLE = 3'd0, S_BIAS = 3'd1, S_LEAK = 3'd2, S_SPK = 3'd3, S_DONE = 3'd4;

  // ------------------------------------------------------------------ always-on domain (clk)
  reg  [2:0] state;                 // written on core_clk
  reg        row_q;                 // a weight row is selected in this cycle (written on core_clk)
  reg        en_r, tick_r;                                       // the two registers on the ungated clock
  wire       en_q, tick_q;                                       // the same a few ns later (hold, rtl/neat_hold.v)
  neat_hold u_h_en   (.a(en_r),   .y(en_q));
  neat_hold u_h_tick (.a(tick_r), .y(tick_q));
  wire       tick_now  = tick | tick_q;
  wire       tick_take = (state == S_IDLE) & en_q & tick_now;     // the core takes the tick at this clock edge
  wire       en_d = reset | ev_valid | tick | tick_q | (state != S_IDLE) | row_q;
  always @(posedge clk) begin
    en_r <= en_d;
    if (reset) tick_r <= 1'b0;
    else if (tick_take) tick_r <= 1'b0;
    else if (tick) tick_r <= 1'b1;                                // the tick is latched until the core is clocked
  end
  assign clk_req = en_d | en_q;
  wire core_clk;
  `NEAT_ICG(u_icg_core, clk, en_q, core_clk)

  // Hold shields for primary-input / depth-0 -> depth-1/2 crossings
  wire       rst_q;
  wire [6:0] ev_ch_q;
  neat_hold #(.N(6)) u_h_rst (.a(reset), .y(rst_q));
  genvar ge;
  generate
    for (ge = 0; ge < 7; ge = ge + 1) begin : g_evch_hold
      neat_hold #(.N(6)) u_h_evch (.a(ev_ch[ge]), .y(ev_ch_q[ge]));
    end
  endgenerate

  // ------------------------------------------------------------------ configuration: 2-level wr_clk subtree + N=8 shields
  // NCW addressed words of 32 bits; word a holds bias bytes 4a..4a+3 for a < H/4, then for every integrator r the
  // W2 weights of x and those of y, two per word. One root gate u_icg_wr clocks the 224-bit (7x32) depth-1 staging
  // shift register stg and all depth-2 NW/4 bias banks (128 dfxtp_1 each) and NW2/8 W2 banks (8*2*WB dfxtp_1 each),
  // toggling 0 times during inference.
  assign cfg_ready = 1'b1;
  localparam integer NW_Q  = NW / 4;
  localparam integer NW_R  = NW % 4;
  localparam integer NW2_O = NW2 / 8;
  localparam integer NW2_R = NW2 % 8;
  wire wr_clk;
  `NEAT_ICG(u_icg_wr, clk, cfg_valid, wr_clk)
  wire [31:0] cfg_data_dly;
  wire [9:0]  cfg_addr_dly;
  genvar ga, gk;
  generate
    for (ga = 0; ga < 32; ga = ga + 1) begin : g_cd_hold
      neat_hold #(.N(8)) u_h_cd (.a(cfg_data[ga]), .y(cfg_data_dly[ga]));
    end
    for (ga = 0; ga < 10; ga = ga + 1) begin : g_ca_hold
      neat_hold #(.N(8)) u_h_ca (.a(cfg_addr[ga]), .y(cfg_addr_dly[ga]));
    end
  endgenerate
  reg [223:0] stg;
  always @(posedge wr_clk) stg <= {cfg_data_dly, stg[223:32]};
  wire [223:0] stg_dly;
  generate
    for (ga = 0; ga < 224; ga = ga + 1) begin : g_stg_hold
      if ((ga >= 128) || ((ga % 32) < WB) || (((ga % 32) >= 16) && ((ga % 32) < (16 + WB)))) begin : g_sh
        neat_hold #(.N(8)) u_h_stg (.a(stg[ga]), .y(stg_dly[ga]));
      end else begin : g_unused
        assign stg_dly[ga] = 1'b0;
      end
    end
  endgenerate
  wire [255:0] stg_full = {cfg_data_dly, stg_dly};
  wire [32*NCW-1:0] cfg;
  generate
    for (ga = 0; ga < NW_Q; ga = ga + 1) begin : g_bias_quad
      wire b_clk;
      `NEAT_ICG(u_icg_b, wr_clk, (cfg_addr_dly == 4 * ga + 3), b_clk)
      reg [127:0] wq;
      always @(posedge b_clk) wq <= stg_full[128 +: 128];
      assign cfg[128*ga +: 128] = wq;
    end
    if (NW_R > 0) begin : g_bias_rem
      wire b_rem_clk;
      `NEAT_ICG(u_icg_b_rem, wr_clk, (cfg_addr_dly == NW - 1), b_rem_clk)
      reg [32*NW_R-1:0] wq;
      always @(posedge b_rem_clk) wq <= stg_full[256 - 32*NW_R +: 32*NW_R];
      assign cfg[128*NW_Q +: 32*NW_R] = wq;
    end
    for (ga = 0; ga < NW2_O; ga = ga + 1) begin : g_w2_oct
      wire w2_clk;
      `NEAT_ICG(u_icg_w2, wr_clk, (cfg_addr_dly == NW + 8 * ga + 7), w2_clk)
      wire [16*WB-1:0] w2_d;
      reg  [16*WB-1:0] wq;
      for (gk = 0; gk < 8; gk = gk + 1) begin : g_pack
        assign w2_d[2*WB*gk +: 2*WB] = {stg_full[32*gk + 16 +: WB], stg_full[32*gk + 0 +: WB]};
        assign cfg[32*(NW + 8*ga + gk) +: 32] =
          {{(16-WB){1'b0}}, wq[2*WB*gk + WB +: WB], {(16-WB){1'b0}}, wq[2*WB*gk +: WB]};
      end
      always @(posedge w2_clk) wq <= w2_d;
    end
    if (NW2_R > 0) begin : g_w2_rem
      wire w2_rem_clk;
      `NEAT_ICG(u_icg_w2_rem, wr_clk, (cfg_addr_dly == NCW - 1), w2_rem_clk)
      wire [2*NW2_R*WB-1:0] w2_rem_d;
      reg  [2*NW2_R*WB-1:0] wq;
      for (gk = 0; gk < NW2_R; gk = gk + 1) begin : g_pack_rem
        localparam integer SSLOT = 8 - NW2_R + gk;
        assign w2_rem_d[2*WB*gk +: 2*WB] = {stg_full[32*SSLOT + 16 +: WB], stg_full[32*SSLOT + 0 +: WB]};
        assign cfg[32*(NW + 8*NW2_O + gk) +: 32] =
          {{(16-WB){1'b0}}, wq[2*WB*gk + WB +: WB], {(16-WB){1'b0}}, wq[2*WB*gk +: WB]};
      end
      always @(posedge w2_rem_clk) wq <= w2_rem_d;
    end
  endgenerate
  wire [8*H-1:0] cfg_b = cfg[8*H-1:0];

  // ------------------------------------------------------------------ control (core_clk)
  reg           bias_q;             // this cycle adds the bias row (every group)
  reg           leak;               // this cycle is the leak / fire / reset cycle (every group)
  reg  [NG-1:0] rq;                 // group g adds its selected row in this cycle
  reg  [H-1:0]  spk;                // spikes of this bin that are still to be served
  wire [H-1:0]  grant   = spk & (~spk + 1'b1);                    // the lowest pending spike, one-hot
  wire          any_spk = |spk;
  assign ev_ready = (state == S_IDLE) & en_q & ~tick_q;
  wire   ev_take  = ev_valid & ev_ready & ev_ok;
  wire   ev_take_q;
  neat_hold #(.N(6)) u_h_ev_take (.a(ev_take), .y(ev_take_q));
  wire   spk_take_c = (state == S_SPK) & any_spk;
  wire [NG-1:0] grant_g;            // the granted spike belongs to group g
  genvar gq;
  generate for (gq = 0; gq < NG; gq = gq + 1) begin : g_gq
    assign grant_g[gq] = |grant[gq*G +: G];
  end endgenerate
  // the groups whose row changes now: every group for an event (an input row), only the spike's own group for a
  // recurrent row (Wr is block-diagonal with blocks of G neurons: the row is zero outside the group)
  wire [NG-1:0] upd_c = {NG{ev_take}} | ({NG{spk_take_c}} & grant_g);
  always @(posedge core_clk) begin
    if (rst_q) begin
      state <= S_IDLE; row_q <= 1'b0; bias_q <= 1'b0; leak <= 1'b0; rq <= {NG{1'b0}};
    end else begin
      bias_q <= 1'b0; leak <= 1'b0;
      rq <= upd_c; row_q <= |upd_c;                               // the selected rows are added in the next cycle
      case (state)
        S_IDLE: if (tick_now) begin state <= S_BIAS; bias_q <= 1'b1; end
        S_BIAS: begin state <= S_LEAK; leak <= 1'b1; end          // the bias row is added at this edge
        S_LEAK: state <= S_SPK;                                   // leak, fire and reset at this edge
        S_SPK:  if (!any_spk) state <= S_DONE;                    // one spike per cycle (spk_take)
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end
  assign out_valid = (state == S_DONE);

  // Depth-1 (core_clk) -> Depth-2 (leaf_clk) hold shields (N=4)
  wire [2:0]    state_dly;
  wire          bias_q_dly, leak_dly;
  wire [NG-1:0] rq_dly;
  neat_hold #(.N(4)) u_h_st0  (.a(state[0]), .y(state_dly[0]));
  neat_hold #(.N(4)) u_h_st1  (.a(state[1]), .y(state_dly[1]));
  neat_hold #(.N(4)) u_h_st2  (.a(state[2]), .y(state_dly[2]));
  neat_hold #(.N(4)) u_h_bias (.a(bias_q),   .y(bias_q_dly));
  neat_hold #(.N(4)) u_h_leak (.a(leak),     .y(leak_dly));
  generate for (gq = 0; gq < NG; gq = gq + 1) begin : g_rq_hold
    neat_hold #(.N(4)) u_h_rq (.a(rq[gq]), .y(rq_dly[gq]));
  end endgenerate
  wire          spk_take = (state_dly == S_SPK) & any_spk;
  wire [NG-1:0] upd      = {NG{ev_take_q}} | ({NG{spk_take}} & grant_g);

  // the selected weight row of each group as two one-hot codes of its local row number l (0..95 an input channel,
  // 96 + k the recurrent row of the group's neuron k): ra = l / 16, rb = l % 16. A group's codes are registered and
  // change only when the group gets a new row, so its ROM output changes once per row and stays put otherwise.
  localparam integer NL = 96 + G;                                  // local rows of a group
  localparam integer NA = (NL + 15) / 16;
  wire [NA-1:0] ra_ev;
  wire [15:0]   rb_ev;
  genvar ia, ib;
  // Decode the port continuously, including when the first event keeps ev_ch at its initial value of zero.
  generate for (ia = 0; ia < NA; ia = ia + 1) begin : g_event_high
    assign ra_ev[ia] = ({1'b0, ev_ch_q[6:4]} == ia);
  end endgenerate
  generate for (ib = 0; ib < 16; ib = ib + 1) begin : g_event_low
    assign rb_ev[ib] = (ev_ch_q[3:0] == ib);
  end endgenerate
  wire [NG*NA-1:0] ra_all;
  wire [NG*16-1:0] rb_all;
  genvar gc;
  generate for (gc = 0; gc < NG; gc = gc + 1) begin : g_codes
    reg  [NA-1:0] ra, ra_spk;
    reg  [15:0]   rb, rb_spk;
    integer k;
    always @* begin                                                // the granted spike k of this group: row 96 + k
      ra_spk = {NA{1'b0}}; rb_spk = 16'd0;
      for (k = 0; k < G; k = k + 1) begin
        if (grant[gc*G + k]) begin
          ra_spk[(96 + k) / 16] = 1'b1;
          rb_spk[(96 + k) % 16] = 1'b1;
        end
      end
    end
    wire r_clk;
    `NEAT_ICG(u_icg_r, core_clk, rst_q | upd[gc], r_clk)
    always @(posedge r_clk) begin
      if (rst_q)          begin ra <= {NA{1'b0}}; rb <= 16'd0; end
      else if (ev_take_q) begin ra <= ra_ev;      rb <= rb_ev;  end
      else                begin ra <= ra_spk;     rb <= rb_spk; end
    end
    assign ra_all[gc*NA +: NA] = ra;
    assign rb_all[gc*16 +: 16] = rb;
  end endgenerate

  // ------------------------------------------------------------------ the neurons
  wire [8*H-1:0] w_rom;
  neat_rom u_rom (.ra(ra_all), .rb(rb_all), .w(w_rom));
  // A disconnected neuron has no drive, bias or outgoing recurrence in any image.
  localparam [H-1:0] ACTIVE_NEURONS = `NEAT_LIVE;
  wire [H-1:0]  fire;
  genvar gg, gj, gb;
  generate
    for (gj = 0; gj < H; gj = gj + 1) begin : g_n
      reg  [V_BITS-1:0] v;
      wire [V_BITS-1:0] d;                                        // the next membrane (rtl/neat_neuron.v)
      wire [V_BITS-1:0] vd;                                       // the membrane as the neuron's logic sees it
      wire n_clk;
      if (ACTIVE_NEURONS[gj]) begin : live
      // Hold: at the fast corner the flow's repair wants every flip-flop-to-flip-flop path at least 0.3 ns longer than
      // the clock uncertainty of 0.25 ns. A membrane's loop through its own neuron is shorter, and the repair would put
      // delay cells inside the neuron's logic, where they switch with every glitch of an update. One delay cell per
      // membrane bit, at the flip-flop's output, makes the loop long enough and switches only when the bit changes.
`ifdef NEAT_SYNTH
      for (gb = 0; gb < V_BITS; gb = gb + 1) begin : g_dq
        sky130_fd_sc_hd__dlygate4sd3_1 u_dq (.A(v[gb]), .X(vd[gb]));
      end
`else
      assign vd = v;
`endif
      // One depth-2 clock gate per neuron, on core_clk: the membrane is clocked only in the cycles that change
      // it. A weight of zero (ROM row of the neuron's group, or bias byte) leaves it as it is, and so does the leak
      // cycle while 0 <= v < 2^K1 (then v >>> K1 is zero and the neuron cannot fire). In those cycles the neuron's
      // adder does not see the bias or leak select either, so that its logic stays quiet.
      wire n_bnz = |cfg_b[8*gj +: 8];
      wire n_rnz = |w_rom[8*gj +: 8];
      wire n_vnz = |vd[V_BITS-1:`NEAT_K1(gj)];
      wire n_en  = rst_q | (leak_dly & n_vnz) | (bias_q_dly & n_bnz) | (rq_dly[gj / G] & n_rnz);
      neat_nrn #(.K1(`NEAT_K1(gj)), .V_BITS(V_BITS), .TH_LOG(TH_LOG),
                 .OMIT_POS_CLAMP(POS_CLAMP_SAFE[gj])) u_n (.v(vd), .wr(w_rom[8*gj +: 8]),
        .wb(cfg_b[8*gj +: 8]), .bias_q(bias_q_dly & n_bnz), .leak(leak_dly & n_vnz), .reset(rst_q), .d(d), .fire(fire[gj]));
      `NEAT_ICG(u_icg_n, core_clk, n_en, n_clk)
      always @(posedge n_clk) v <= d;
      end else begin : removed
        assign n_clk = 1'b0;
        assign d = {V_BITS{1'b0}};
        assign vd = {V_BITS{1'b0}};
        assign fire[gj] = 1'b0;
      end
    end
  endgenerate

  // ------------------------------------------------------------------ spikes and read-out
  // the spike register: one depth-2 clock gate per block of 16 neurons on core_clk; the leak cycle writes every block,
  // a spike cycle only the block of the granted spike
  genvar gs;
  generate for (gs = 0; gs < H / 16; gs = gs + 1) begin : g_spk
    wire s_clk;
    `NEAT_ICG(u_icg_s, core_clk, rst_q | leak_dly | (spk_take & (|grant[16*gs +: 16])), s_clk)
    always @(posedge s_clk) spk[16*gs +: 16] <= rst_q ? 16'd0 : leak_dly ? fire[16*gs +: 16] :
                                                (spk[16*gs +: 16] & ~grant[16*gs +: 16]);
  end endgenerate

  // read-out: R leaky integrators per axis, integrator r with leak shift K2(r) and WB + 4 + K2(r) bits; the W2 weight
  // of the granted neuron (WB bits, in a 16-bit field of the configuration words) comes from the configuration flops
  // through a one-hot AND-OR; y = sum of o[r] >>> S2(r)
  localparam integer YB = WB + 16;                                  // width of the combined output y (K2 <= 10)
  wire o_clk;
  `NEAT_ICG(u_icg_o, core_clk, rst_q | leak_dly | spk_take, o_clk)
  wire [YB*R-1:0] yx_r, yy_r;
  genvar gr;
  generate for (gr = 0; gr < R; gr = gr + 1) begin : g_ro
    localparam integer KR = `NEAT_K2(gr);
    localparam integer OB = WB + 4 + KR;
    wire [16*H-1:0] cx = cfg[8*H + 16*H*(2*gr)     +: 16*H];
    wire [16*H-1:0] cy = cfg[8*H + 16*H*(2*gr + 1) +: 16*H];
    reg  [WB-1:0] wx, wy;
    integer k;
    always @* begin
      wx = {WB{1'b0}}; wy = {WB{1'b0}};
      for (k = 0; k < H; k = k + 1) begin
        wx = wx | (cx[16*k +: WB] & {WB{grant[k]}});
        wy = wy | (cy[16*k +: WB] & {WB{grant[k]}});
      end
    end
    reg  signed [OB-1:0] ox, oy;
    wire signed [OB:0] sx = {ox[OB-1], ox} + {{(OB-WB+1){wx[WB-1]}}, wx};
    wire signed [OB:0] sy = {oy[OB-1], oy} + {{(OB-WB+1){wy[WB-1]}}, wy};
    wire [OB-1:0] nx = (~sx[OB] & sx[OB-1]) ? {1'b0, {(OB-1){1'b1}}} :
                       (sx[OB] & ~sx[OB-1]) ? {1'b1, {(OB-1){1'b0}}} : sx[OB-1:0];
    wire [OB-1:0] ny = (~sy[OB] & sy[OB-1]) ? {1'b0, {(OB-1){1'b1}}} :
                       (sy[OB] & ~sy[OB-1]) ? {1'b1, {(OB-1){1'b0}}} : sy[OB-1:0];
    always @(posedge o_clk) begin
      if (rst_q)         begin ox <= {OB{1'b0}}; oy <= {OB{1'b0}}; end
      else if (leak_dly) begin ox <= ox - (ox >>> KR); oy <= oy - (oy >>> KR); end
      else               begin ox <= nx; oy <= ny; end
    end
    wire signed [OB-1:0] shx = ox >>> `NEAT_S2(gr);
    wire signed [OB-1:0] shy = oy >>> `NEAT_S2(gr);
    assign yx_r[YB*gr +: YB] = {{(YB-OB){shx[OB-1]}}, shx};
    assign yy_r[YB*gr +: YB] = {{(YB-OB){shy[OB-1]}}, shy};
  end endgenerate
  reg signed [YB-1:0] yx, yy;
  integer ir;
  always @* begin
    yx = {YB{1'b0}}; yy = {YB{1'b0}};
    for (ir = 0; ir < R; ir = ir + 1) begin
      yx = yx + $signed(yx_r[YB*ir +: YB]);
      yy = yy + $signed(yy_r[YB*ir +: YB]);
    end
  end
  // ------------------------------------------------------------------ output: optional high-pass
  // out = y - mean(y), the mean a leaky running average with time constant 2^HP bins: removes the slow drift of the
  // decoded velocity (the mean of a velocity over many seconds is zero). lp holds the mean scaled by 2^HP and is
  // updated once per bin, at the end of the out_valid cycle.
  generate if (HP > 0) begin : g_hp
    reg  signed [YB+HP-1:0] lpx, lpy;
    wire signed [YB+HP-1:0] mx = lpx >>> HP;
    wire signed [YB+HP-1:0] my = lpy >>> HP;
    wire signed [YB:0] hx = {yx[YB-1], yx} - mx[YB:0];
    wire signed [YB:0] hy = {yy[YB-1], yy} - my[YB:0];
    wire hp_clk;
    `NEAT_ICG(u_icg_hp, core_clk, rst_q | (state_dly == S_DONE), hp_clk)
    always @(posedge hp_clk) begin
      if (rst_q) begin lpx <= {(YB+HP){1'b0}}; lpy <= {(YB+HP){1'b0}}; end
      else begin
        lpx <= lpx + {{(HP-1){hx[YB]}}, hx};
        lpy <= lpy + {{(HP-1){hy[YB]}}, hy};
      end
    end
    assign out_x = {{(31-YB){hx[YB]}}, hx};
    assign out_y = {{(31-YB){hy[YB]}}, hy};
  end else begin : g_nohp
    assign out_x = {{(32-YB){yx[YB-1]}}, yx};
    assign out_y = {{(32-YB){yy[YB-1]}}, yy};
  end endgenerate
endmodule
