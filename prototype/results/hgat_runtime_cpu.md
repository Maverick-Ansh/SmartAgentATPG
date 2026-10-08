# Stage 3.5 encoder runtime

Bare encoder, untrained, hidden 32, flow `techmap`, device `cpu`, 4 torch threads, one process, median of 15 calls (torch 2.10.0+cu128). forward = no_grad eval; fwd+bwd = one backward through all K steps.

Graphs: c432 (325 nodes, 462 edges), c6288 (4496 nodes, 6801 edges), c7552 (3609 nodes, 5477 edges)

| config | K | params | c432 fwd ms | c432 fwd+bwd ms | c6288 fwd ms | c6288 fwd+bwd ms | c7552 fwd ms | c7552 fwd+bwd ms |
|---|---|---|---|---|---|---|---|---|
| `hgat:stacked:4` | 4 | 32,832 | 5.7 | 13.9 | 20.1 | 50.4 | 14.4 | 41.5 |
| `hgat:shared:4` | 4 | 10,224 | 5.8 | 14.3 | 15.5 | 49.3 | 14.2 | 42.1 |
| `hgat:shared:8` | 8 | 10,224 | 11.3 | 28.4 | 31.5 | 97.9 | 27.9 | 84.6 |
| `hgat:shared:16` | 16 | 10,224 | 23.5 | 56.6 | 63.9 | 202.0 | 55.9 | 163.0 |
| `hgat:shared:32` | 32 | 10,224 | 45.8 | 112.1 | 130.6 | 390.0 | 112.1 | 343.4 |
| `hgat:inject:16` | 16 | 10,224 | 24.7 | 56.8 | 66.7 | 197.9 | 59.7 | 169.4 |
| `hgat:inject:32` | 32 | 10,224 | 48.3 | 111.5 | 134.0 | 396.8 | 116.8 | 345.1 |
| `hgat:inject:64` | 64 | 10,224 | 94.8 | 233.0 | 266.5 | 787.6 | 232.7 | 690.0 |
