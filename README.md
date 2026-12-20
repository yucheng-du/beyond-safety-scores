# Beyond Safety Scores

**Beyond Safety Scores: Safety Gains Can Hide Language and Validity Losses**

Yucheng Du, Yi Nian, Mingyang Wu, Yue Zhao, and Xiyang Hu

**[Data](data/README.md) · [Protocol example](examples/README.md) · [Figures](figures/v1/README.md)**

We audit SafeNudge, SteerMoE, and AdaSteer across five languages. For each
intervention, we check how often a higher safety score comes with a valid
response in the requested language.

## Reproduce the results

Use Python 3.12 and Make. The analysis uses only the Python standard library.

```bash
make reproduce
make test
make example
```

`make reproduce` rebuilds the results from aggregate counts and checks the
files in `outputs/` against the reference checksums. The analysis uses the
recorded judgments and makes no model calls. `make example` runs the protocol
on nine synthetic pairs.
