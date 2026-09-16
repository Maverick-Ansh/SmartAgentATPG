// ISCAS-85 c17 -- the smallest benchmark in the suite.
//
// Reference (c17.bench, ISCAS-85 / Brglez & Fujiwara 1985):
//     5 inputs, 2 outputs, 6 NAND gates, 0 inverters
//     10 = NAND(1, 3)     16 = NAND(2, 11)    22 = NAND(10, 16)
//     11 = NAND(3, 6)     19 = NAND(11, 7)    23 = NAND(16, 19)
//
// Written behaviourally (not as gate primitives) on purpose: the pipeline
// must survive whatever Yosys decides to synthesise, not a netlist we
// hand-placed for it. Net G11 is the fanout stem -- it feeds both G16 and
// G19 -- which is what makes c17 a non-trivial ATPG example at 6 gates.
module c17 (
    input  wire G1, G2, G3, G6, G7,
    output wire G22, G23
);
    wire G10, G11, G16, G19;

    assign G10 = ~(G1  & G3);
    assign G11 = ~(G3  & G6);
    assign G16 = ~(G2  & G11);
    assign G19 = ~(G11 & G7);
    assign G22 = ~(G10 & G16);
    assign G23 = ~(G16 & G19);
endmodule
