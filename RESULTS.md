# Experiment Results

## Final Configurations

### NFE <= 20

- FID: 9.01919
- Estimated NFE: 19
- Solver: Heun
- Steps: 10
- Discretization: EDM
- Schedule: linear
- Scaling: none
- Stochastic: false
- Noise scale: 0.0

### NFE <= 50

- FID: 7.42649
- Estimated NFE: 47
- Solver: Heun
- Steps: 24
- Discretization: EDM
- Schedule: linear
- Scaling: none
- Stochastic: true
- Noise scale: 0.1

## Report Table

| Budget | Baseline FID | Best FID | Improvement | Baseline NFE | Best NFE |
| --- | ---: | ---: | ---: | ---: | ---: |
| NFE <= 20 | 13.71720 | 9.01919 | 4.69801 | 20 | 19 |
| NFE <= 50 | 7.64972 | 7.42649 | 0.22323 | 49 | 47 |

The machine-readable version of this table is `results/report_ready_summary.csv`.
