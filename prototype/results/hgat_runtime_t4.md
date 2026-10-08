# Stage 3.5 encoder runtime

Bare encoder, untrained, hidden 32, flow `techmap`, device `cuda:0`, 1 torch threads, one process, median of 15 calls (torch 2.10.0+cu128). forward = no_grad eval; fwd+bwd = one backward through all K steps.

Graphs: c432 (325 nodes, 462 edges), c6288 (4496 nodes, 6801 edges), c7552 (3609 nodes, 5477 edges)

| config | K | params | c432 fwd ms | c432 fwd+bwd ms | c6288 fwd ms | c6288 fwd+bwd ms | c7552 fwd ms | c7552 fwd+bwd ms |
|---|---|---|---|---|---|---|---|---|
| `hgat:stacked:4` | 4 | 32,832 | 5.4 | 15.6 | 5.5 | 17.7 | 5.4 | 18.5 |
| `hgat:shared:4` | 4 | 10,224 | 5.6 | 16.0 | 5.6 | 17.9 | 5.5 | 18.0 |
| `hgat:shared:8` | 8 | 10,224 | 10.9 | 31.0 | 10.8 | 35.6 | 10.9 | 35.1 |
| `hgat:shared:16` | 16 | 10,224 | 22.1 | 61.7 | 21.7 | 69.1 | 21.7 | 68.9 |
| `hgat:shared:32` | 32 | 10,224 | 42.7 | 122.3 | 43.8 | 139.4 | 43.8 | 137.6 |
| `hgat:inject:16` | 16 | 10,224 | 21.7 | 62.2 | 22.5 | 71.6 | 22.6 | 69.9 |
| `hgat:inject:32` | 32 | 10,224 | 43.1 | 123.1 | 44.0 | 140.4 | 43.8 | 140.3 |
| `hgat:inject:64` | 64 | 10,224 | 87.2 | 248.3 | 89.3 | 282.1 | 87.6 | 282.2 |
