`timescale 1ns/1ps
// A chain of N delay cells for hold time: y follows a some nanoseconds later. In RTL simulation it is a wire. Under
// synthesis (NEAT_SYNTH, defined by the flow) it is N cells sky130_fd_sc_hd__dlygate4sd3_1 in series.
//
// Why: the few flip-flops on the ungated clock (the enable and tick registers of both parts) launch into flip-flops
// behind clock gates and clock trees, whose clock arrives 1 to 2 ns later. The flow repairs such hold paths at the
// typical corner with a margin of 0.3 ns. In our own layout of the hybrid (die 3.05 mm x 3.06 mm) that left five
// paths from these registers short at the fast corner, by up to 0.27 ns, and the layout was rejected. With the delay
// in the design the paths are long enough at every corner; the clock period of 200 ns leaves 116 ns of setup slack.
module neat_hold #(parameter integer N = 6) (input wire a, output wire y);
`ifdef NEAT_SYNTH
  wire [N:0] t;
  assign t[0] = a;
  genvar g;
  generate
    for (g = 0; g < N; g = g + 1) begin : g_d
      sky130_fd_sc_hd__dlygate4sd3_1 u_d (.A(t[g]), .X(t[g+1]));
    end
  endgenerate
  assign y = t[N];
`else
  assign y = a;
`endif
endmodule
