// A deliberately awkward little circuit. It exists to prove the pipeline is
// not c17-shaped, by exercising everything c17 does not have:
//
//   * multi-bit ports, so `splitnets -ports` has to do real work
//   * XOR and MUX, whose input pins are NOT interchangeable (getting port
//     order wrong here changes the function, and the simulator will notice)
//   * an output tied to a constant, so a CONST0 node has to be invented
//   * an output wired straight from an input, so a primary output's driver
//     is a primary input with no gate in between
module mux_xor (
    input  wire [1:0] a,
    input  wire [1:0] b,
    input  wire       sel,
    output wire [1:0] y,
    output wire       parity,
    output wire       tied,
    output wire       passthru
);
    assign y        = sel ? (a ^ b) : (a & b);
    assign parity   = ^{a, b};
    assign tied     = 1'b0;
    assign passthru = sel;
endmodule
