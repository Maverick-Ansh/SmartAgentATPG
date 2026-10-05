// ISCAS-85 c17 as a gate-level netlist: the published 6-NAND structure,
// instance for instance.
//
//     10 = NAND(1, 3)     16 = NAND(2, 11)    22 = NAND(10, 16)
//     11 = NAND(3, 6)     19 = NAND(11, 7)    23 = NAND(16, 19)
//
// circuits/c17.v writes the same function behaviourally, and Yosys then has
// to pick a structure for it: without abc it becomes AND+NOT pairs, and with
// `abc -g NAND` it becomes six NANDs but abc renames G10/G11/G16/G19. This
// file instantiates Yosys's own `$_NAND_` primitive directly, so the default
// (techmap) flow has nothing left to restructure. The graph is the published
// netlist, and every net keeps its ISCAS name. Gate gNN drives net GNN.
//
// Fan-out stems: G3 -> {G10, G11}, G11 -> {G16, G19}, G16 -> {G22, G23}.
module c17_gates (
    input  wire G1, G2, G3, G6, G7,
    output wire G22, G23
);
    wire G10, G11, G16, G19;

    \$_NAND_ g10 (.A(G1),  .B(G3),  .Y(G10));
    \$_NAND_ g11 (.A(G3),  .B(G6),  .Y(G11));
    \$_NAND_ g16 (.A(G2),  .B(G11), .Y(G16));
    \$_NAND_ g19 (.A(G11), .B(G7),  .Y(G19));
    \$_NAND_ g22 (.A(G10), .B(G16), .Y(G22));
    \$_NAND_ g23 (.A(G16), .B(G19), .Y(G23));
endmodule
