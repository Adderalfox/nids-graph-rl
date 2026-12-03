# rl_env results (mean ± std over seeds; diagonal = in-dataset test rows)

## Run time (minutes)

| model | source | runs | train min | eval min |
|---|---|---|---|---|
| d3qn-mlp-cal-no_host_fingerprint_full | ton | 3 | 14.2±0.1 | 0.3±0.0 |
| d3qn-mlp-cal-no_host_fingerprint_quick | ton | 3 | - | - |
| d3qn-mlp-no_host_fingerprint | ton | 1 | - | - |
| d3qn-mlp-no_host_fingerprint | unsw | 1 | - | - |
| d3qn-mlp-no_host_fingerprint_full | ton | 3 | 14.2±0.1 | 0.3±0.0 |
| d3qn-mlp-no_host_fingerprint_quick | ton | 3 | - | - |
| edgemlp-d3qn-cal-no_host_fingerprint_full_nomp | ton | 1 | - | - |
| edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp | ton | 3 | 8.8±2.1 | 0.3±0.1 |
| edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp | ton | 3 | - | - |
| edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp | ton | 3 | 1.8±0.2 | 0.4±0.1 |
| edgemlp-d3qn-no_host_fingerprint_full_nomp | ton | 1 | - | - |
| edgemlp-d3qn-no_host_fingerprint_full_rel_nomp | ton | 3 | 8.8±2.1 | 0.3±0.0 |
| edgemlp-d3qn-no_host_fingerprint_quick_nomp | ton | 3 | - | - |
| edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp | ton | 3 | 1.8±0.2 | 0.4±0.1 |
| edgemlp-sup-block-no_host_fingerprint_nomp | ton | 1 | - | - |
| edgemlp-sup-inspect-no_host_fingerprint_nomp | ton | 1 | - | - |
| gat2-d3qn-cal-no_host_fingerprint | ton | 1 | - | - |
| gat2-d3qn-cal-no_host_fingerprint_full | ton | 1 | - | - |
| gat2-d3qn-cal-no_host_fingerprint_full_rel | ton | 2 | 31.1±0.5 | 0.8±0.2 |
| gat2-d3qn-cal-no_host_fingerprint_quick | ton | 3 | - | - |
| gat2-d3qn-cal-no_host_fingerprint_quick_nonode | ton | 3 | - | - |
| gat2-d3qn-cal-no_host_fingerprint_quick_rel | ton | 3 | 4.1±1.3 | 0.5±0.1 |
| gat2-d3qn-no_host_fingerprint | ton | 1 | - | - |
| gat2-d3qn-no_host_fingerprint_full | ton | 1 | - | - |
| gat2-d3qn-no_host_fingerprint_full_rel | ton | 2 | 31.1±0.5 | 0.8±0.3 |
| gat2-d3qn-no_host_fingerprint_quick | ton | 3 | - | - |
| gat2-d3qn-no_host_fingerprint_quick_nonode | ton | 3 | - | - |
| gat2-d3qn-no_host_fingerprint_quick_rel | ton | 3 | 4.1±1.3 | 0.5±0.1 |
| gat2-sup-block-no_host_fingerprint | ton | 1 | - | - |
| gat2-sup-inspect-no_host_fingerprint | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint | cic | 1 | - | - |
| hgb-pair-block-no_host_fingerprint | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint | unsw | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+flowcount | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+pkt_size | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+proto | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+retrans | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+tcp_flags | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+timing | ton | 1 | - | - |
| hgb-pair-block-no_host_fingerprint+volume | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint | cic | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint | unsw | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+flowcount | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+pkt_size | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+proto | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+retrans | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+tcp_flags | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+timing | ton | 1 | - | - |
| hgb-pair-inspect-no_host_fingerprint+volume | ton | 1 | - | - |

## d3qn-mlp-cal-no_host_fingerprint_full: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.040±0.052 | 0.654±0.163 | 0.903±0.039 | 0.486±0.001 |

## d3qn-mlp-cal-no_host_fingerprint_full: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.396±0.296 | 0.772±0.108 | 0.989±0.002 | 0.402±0.108 |

## d3qn-mlp-cal-no_host_fingerprint_full: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.258±0.228 | 0.447±0.277 | 0.670±0.057 | 0.042±0.057 |

## d3qn-mlp-cal-no_host_fingerprint_full: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.000±0.000 | 0.011±0.002 | 0.001±0.002 |

## d3qn-mlp-cal-no_host_fingerprint_full: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000±0.000 |

## d3qn-mlp-cal-no_host_fingerprint_full: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.021±0.030 | 0.124±0.122 | 0.331±0.047 | 0.000±0.000 |

## d3qn-mlp-cal-no_host_fingerprint_full: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.000±0.000 | 0.004±0.001 | 0.000±0.000 |

## d3qn-mlp-cal-no_host_fingerprint_quick: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.105±0.110 | 0.464±0.006 | 0.517±0.079 | 0.489±0.001 |

## d3qn-mlp-cal-no_host_fingerprint_quick: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.662±0.282 | 0.593±0.182 | 0.828±0.089 | 0.461±0.142 |

## d3qn-mlp-cal-no_host_fingerprint_quick: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.573±0.282 | 0.226±0.304 | 0.132±0.186 | 0.006±0.006 |

## d3qn-mlp-cal-no_host_fingerprint_quick: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.000±0.000 | 0.054±0.055 | 0.001±0.002 |

## d3qn-mlp-cal-no_host_fingerprint_quick: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000±0.000 |

## d3qn-mlp-cal-no_host_fingerprint_quick: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.001±0.001 | 0.003±0.004 | 0.027±0.036 | 0.000±0.000 |

## d3qn-mlp-cal-no_host_fingerprint_quick: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.000±0.000 | 0.039±0.046 | 0.000±0.001 |

## d3qn-mlp-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.369 | 0.687 | 0.720 | 0.341 |
| unsw | 0.201 | 0.440 | 0.176 | 0.994 |

## d3qn-mlp-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.699 | 0.739 | 0.987 | 0.356 |
| unsw | 0.341 | 0.256 | 0.222 | 1.000 |

## d3qn-mlp-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.410 | 0.576 | 0.735 | 0.010 |
| unsw | 0.000 | 0.006 | 0.004 | 0.999 |

## d3qn-mlp-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.135 | 0.154 | 0.212 | 0.503 |
| unsw | 0.664 | 0.367 | 0.964 | 0.002 |

## d3qn-mlp-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.287 |
| unsw | - | - | 0.403 | - |

## d3qn-mlp-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.360 | 0.318 | 0.483 | 0.124 |
| unsw | 0.088 | 0.152 | 0.327 | 0.372 |

## d3qn-mlp-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.018 | 0.039 | 0.177 | 0.237 |
| unsw | 0.074 | 0.045 | 0.472 | 0.000 |

## d3qn-mlp-no_host_fingerprint_full: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.238±0.171 | 0.609±0.091 | 0.685±0.048 | 0.294±0.105 |

## d3qn-mlp-no_host_fingerprint_full: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.426±0.315 | 0.774±0.117 | 0.983±0.003 | 0.377±0.074 |

## d3qn-mlp-no_host_fingerprint_full: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.239±0.217 | 0.409±0.284 | 0.673±0.107 | 0.044±0.059 |

## d3qn-mlp-no_host_fingerprint_full: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.192±0.040 | 0.254±0.082 | 0.256±0.060 | 0.610±0.209 |

## d3qn-mlp-no_host_fingerprint_full: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.392±0.090 |

## d3qn-mlp-no_host_fingerprint_full: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.182±0.217 | 0.475±0.100 | 0.480±0.003 | 0.169±0.030 |

## d3qn-mlp-no_host_fingerprint_full: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.030±0.004 | 0.071±0.015 | 0.206±0.054 | 0.334±0.056 |

## d3qn-mlp-no_host_fingerprint_quick: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.424±0.164 | 0.525±0.054 | 0.415±0.125 | 0.234±0.082 |

## d3qn-mlp-no_host_fingerprint_quick: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.619±0.254 | 0.655±0.171 | 0.838±0.080 | 0.447±0.128 |

## d3qn-mlp-no_host_fingerprint_quick: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.346±0.145 | 0.208±0.279 | 0.234±0.166 | 0.007±0.006 |

## d3qn-mlp-no_host_fingerprint_quick: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.289±0.094 | 0.460±0.061 | 0.544±0.192 | 0.736±0.120 |

## d3qn-mlp-no_host_fingerprint_quick: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.640±0.121 |

## d3qn-mlp-no_host_fingerprint_quick: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.375±0.273 | 0.378±0.042 | 0.471±0.085 | 0.219±0.049 |

## d3qn-mlp-no_host_fingerprint_quick: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.086±0.083 | 0.095±0.020 | 0.408±0.183 | 0.285±0.060 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.002 | 0.484 | 0.924 | 0.486 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.277 | 0.266 | 0.986 | 0.628 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.192 | 0.010 | 0.646 | 0.094 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.013 | 0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.002 | 0.360 | 0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.005 | 0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.026±0.016 | 0.626±0.098 | 0.936±0.006 | 0.484±0.002 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.136±0.093 | 0.750±0.019 | 0.984±0.001 | 0.620±0.107 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.059±0.026 | 0.383±0.263 | 0.618±0.097 | 0.095±0.072 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.001±0.001 | 0.015±0.001 | 0.006±0.008 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000±0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.008±0.007 | 0.070±0.044 | 0.381±0.010 | 0.000±0.000 |

## edgemlp-d3qn-cal-no_host_fingerprint_full_rel_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.000±0.000 | 0.006±0.000 | 0.001±0.002 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.146±0.132 | 0.535±0.085 | 0.555±0.242 | 0.466±0.173 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.315±0.100 | 0.715±0.241 | 0.773±0.190 | 0.508±0.113 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.208±0.172 | 0.050±0.039 | 0.130±0.178 | 0.091±0.128 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.097±0.130 | 0.378±0.276 | 0.249±0.338 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.264±0.232 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.010±0.004 | 0.141±0.190 | 0.483±0.058 | 0.095±0.080 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.019±0.026 | 0.309±0.236 | 0.092±0.121 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.147±0.123 | 0.639±0.169 | 0.573±0.241 | 0.507±0.122 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.230±0.167 | 0.703±0.278 | 0.880±0.116 | 0.666±0.163 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.173±0.176 | 0.392±0.278 | 0.387±0.272 | 0.122±0.112 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.216±0.140 | 0.380±0.270 | 0.183±0.184 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.130±0.072 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.010±0.001 | 0.256±0.103 | 0.384±0.005 | 0.059±0.032 |

## edgemlp-d3qn-cal-no_host_fingerprint_quick_rel_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.051±0.036 | 0.309±0.229 | 0.065±0.053 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.272 | 0.460 | 0.801 | 0.424 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.425 | 0.264 | 0.985 | 0.555 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.354 | 0.010 | 0.699 | 0.078 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.052 | 0.083 | 0.129 | 0.367 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.345 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.075 | 0.002 | 0.451 | 0.128 |

## edgemlp-d3qn-no_host_fingerprint_full_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.008 | 0.016 | 0.094 | 0.173 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.085±0.043 | 0.731±0.053 | 0.538±0.145 | 0.515±0.088 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.153±0.114 | 0.754±0.014 | 0.971±0.010 | 0.601±0.131 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.069±0.038 | 0.494±0.200 | 0.519±0.058 | 0.101±0.074 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.084±0.020 | 0.094±0.042 | 0.461±0.203 | 0.168±0.165 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.194±0.043 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.021±0.007 | 0.325±0.017 | 0.459±0.003 | 0.084±0.014 |

## edgemlp-d3qn-no_host_fingerprint_full_rel_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.012±0.011 | 0.018±0.008 | 0.370±0.169 | 0.067±0.049 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.251±0.058 | 0.660±0.105 | 0.402±0.322 | 0.276±0.130 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.338±0.092 | 0.732±0.252 | 0.770±0.181 | 0.497±0.077 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.205±0.166 | 0.144±0.093 | 0.140±0.182 | 0.090±0.128 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.181±0.106 | 0.241±0.131 | 0.607±0.393 | 0.646±0.206 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.578±0.136 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.037±0.031 | 0.377±0.154 | 0.541±0.082 | 0.243±0.056 |

## edgemlp-d3qn-no_host_fingerprint_quick_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.022±0.009 | 0.051±0.026 | 0.511±0.340 | 0.392±0.055 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.187±0.117 | 0.619±0.145 | 0.437±0.308 | 0.438±0.097 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.236±0.166 | 0.717±0.287 | 0.856±0.118 | 0.641±0.152 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.173±0.176 | 0.373±0.267 | 0.310±0.230 | 0.120±0.110 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.091±0.076 | 0.315±0.115 | 0.571±0.373 | 0.347±0.211 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.455±0.156 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.020±0.010 | 0.374±0.154 | 0.441±0.012 | 0.172±0.040 |

## edgemlp-d3qn-no_host_fingerprint_quick_rel_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.011±0.011 | 0.078±0.033 | 0.472±0.315 | 0.143±0.068 |

## edgemlp-sup-block-no_host_fingerprint_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.016 | 0.759 | 0.811 | 0.571 |

## edgemlp-sup-block-no_host_fingerprint_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.618 | 0.845 | 0.906 | 0.533 |

## edgemlp-sup-block-no_host_fingerprint_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.038 | 0.010 | 0.520 | 0.185 |

## edgemlp-sup-block-no_host_fingerprint_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.066 | 0.011 | 0.101 |

## edgemlp-sup-block-no_host_fingerprint_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.339 |

## edgemlp-sup-block-no_host_fingerprint_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.001 | 0.529 | 0.354 | 0.236 |

## edgemlp-sup-block-no_host_fingerprint_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.009 | 0.008 | 0.072 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.015 | 0.763 | 0.800 | 0.599 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.621 | 0.844 | 0.928 | 0.506 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.038 | 0.010 | 0.521 | 0.169 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.062 | 0.008 | 0.047 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.252 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.001 | 0.291 | 0.207 | 0.093 |

## edgemlp-sup-inspect-no_host_fingerprint_nomp: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.004 | 0.003 | 0.015 |

## gat2-d3qn-cal-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.031 | 0.490 | 0.880 | 0.486 |

## gat2-d3qn-cal-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.098 | 0.924 | 0.977 | 0.636 |

## gat2-d3qn-cal-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.067 | 0.636 | 0.553 | 0.192 |

## gat2-d3qn-cal-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.020 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.008 | 0.357 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.010 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint_full: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.002 | 0.475 | 0.861 | 0.486 |

## gat2-d3qn-cal-no_host_fingerprint_full: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.025 | 0.486 | 0.973 | 0.599 |

## gat2-d3qn-cal-no_host_fingerprint_full: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.012 | 0.028 | 0.244 | 0.153 |

## gat2-d3qn-cal-no_host_fingerprint_full: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.048 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint_full: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint_full: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.355 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint_full: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.000 | 0.034 | 0.000 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.004±0.002 | 0.488±0.006 | 0.919±0.027 | 0.493±0.004 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.028±0.016 | 0.735±0.051 | 0.982±0.000 | 0.558±0.167 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.019±0.016 | 0.029±0.019 | 0.667±0.036 | 0.171±0.164 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.005±0.004 | 0.013±0.002 | 0.004±0.004 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.009±0.001 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.004±0.003 | 0.359±0.054 | 0.004±0.001 |

## gat2-d3qn-cal-no_host_fingerprint_full_rel: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.001±0.001 | 0.005±0.001 | 0.001±0.001 |

## gat2-d3qn-cal-no_host_fingerprint_quick: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.161±0.101 | 0.782±0.221 | 0.604±0.301 | 0.455±0.033 |

## gat2-d3qn-cal-no_host_fingerprint_quick: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.235±0.143 | 0.715±0.365 | 0.843±0.145 | 0.671±0.084 |

## gat2-d3qn-cal-no_host_fingerprint_quick: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.137±0.108 | 0.599±0.409 | 0.272±0.257 | 0.226±0.070 |

## gat2-d3qn-cal-no_host_fingerprint_quick: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.032±0.026 | 0.018±0.012 | 0.332±0.374 | 0.248±0.180 |

## gat2-d3qn-cal-no_host_fingerprint_quick: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.367±0.262 |

## gat2-d3qn-cal-no_host_fingerprint_quick: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.009±0.005 | 0.303±0.210 | 0.509±0.138 | 0.131±0.093 |

## gat2-d3qn-cal-no_host_fingerprint_quick: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.012±0.016 | 0.002±0.002 | 0.263±0.305 | 0.076±0.057 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.106±0.105 | 0.599±0.185 | 0.596±0.212 | 0.471±0.005 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.399±0.058 | 0.439±0.258 | 0.723±0.260 | 0.684±0.101 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.209±0.145 | 0.228±0.304 | 0.141±0.039 | 0.006±0.008 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.011±0.015 | 0.025±0.008 | 0.294±0.196 | 0.132±0.062 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.091±0.126 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.009±0.003 | 0.109±0.141 | 0.402±0.177 | 0.038±0.050 |

## gat2-d3qn-cal-no_host_fingerprint_quick_nonode: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000±0.000 | 0.006±0.005 | 0.236±0.164 | 0.053±0.018 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.196±0.160 | 0.868±0.089 | 0.572±0.213 | 0.624±0.089 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.343±0.264 | 0.903±0.096 | 0.935±0.035 | 0.734±0.093 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.256±0.248 | 0.514±0.361 | 0.447±0.203 | 0.237±0.167 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.012±0.009 | 0.068±0.040 | 0.375±0.234 | 0.074±0.077 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.343±0.118 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.040±0.047 | 0.416±0.076 | 0.455±0.074 | 0.139±0.038 |

## gat2-d3qn-cal-no_host_fingerprint_quick_rel: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.002±0.002 | 0.013±0.006 | 0.303±0.200 | 0.025±0.027 |

## gat2-d3qn-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.081 | 0.563 | 0.412 | 0.396 |

## gat2-d3qn-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.101 | 0.947 | 0.954 | 0.617 |

## gat2-d3qn-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.067 | 0.644 | 0.520 | 0.168 |

## gat2-d3qn-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.146 | 0.369 | 0.641 | 0.489 |

## gat2-d3qn-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.604 |

## gat2-d3qn-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.022 | 0.449 | 0.460 | 0.260 |

## gat2-d3qn-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.041 | 0.084 | 0.323 | 0.198 |

## gat2-d3qn-no_host_fingerprint_full: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.025 | 0.506 | 0.645 | 0.607 |

## gat2-d3qn-no_host_fingerprint_full: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.035 | 0.488 | 0.976 | 0.617 |

## gat2-d3qn-no_host_fingerprint_full: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.023 | 0.046 | 0.505 | 0.192 |

## gat2-d3qn-no_host_fingerprint_full: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.042 | 0.100 | 0.304 | 0.050 |

## gat2-d3qn-no_host_fingerprint_full: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.282 |

## gat2-d3qn-no_host_fingerprint_full: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.010 | 0.050 | 0.457 | 0.114 |

## gat2-d3qn-no_host_fingerprint_full: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.009 | 0.018 | 0.248 | 0.020 |

## gat2-d3qn-no_host_fingerprint_full_rel: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.021±0.016 | 0.618±0.038 | 0.569±0.117 | 0.484±0.264 |

## gat2-d3qn-no_host_fingerprint_full_rel: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.030±0.016 | 0.809±0.097 | 0.983±0.001 | 0.573±0.198 |

## gat2-d3qn-no_host_fingerprint_full_rel: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.020±0.017 | 0.072±0.062 | 0.695±0.019 | 0.231±0.222 |

## gat2-d3qn-no_host_fingerprint_full_rel: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.013±0.000 | 0.234±0.097 | 0.418±0.167 | 0.398±0.376 |

## gat2-d3qn-no_host_fingerprint_full_rel: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.530±0.041 |

## gat2-d3qn-no_host_fingerprint_full_rel: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.002±0.001 | 0.350±0.115 | 0.461±0.003 | 0.234±0.015 |

## gat2-d3qn-no_host_fingerprint_full_rel: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.002±0.001 | 0.039±0.014 | 0.336±0.140 | 0.164±0.146 |

## gat2-d3qn-no_host_fingerprint_quick: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.213±0.122 | 0.731±0.206 | 0.425±0.351 | 0.301±0.159 |

## gat2-d3qn-no_host_fingerprint_quick: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.280±0.171 | 0.715±0.365 | 0.851±0.108 | 0.628±0.066 |

## gat2-d3qn-no_host_fingerprint_quick: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.134±0.096 | 0.587±0.395 | 0.258±0.265 | 0.163±0.052 |

## gat2-d3qn-no_host_fingerprint_quick: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.125±0.034 | 0.132±0.064 | 0.598±0.406 | 0.595±0.310 |

## gat2-d3qn-no_host_fingerprint_quick: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.571±0.169 |

## gat2-d3qn-no_host_fingerprint_quick: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.051±0.035 | 0.331±0.209 | 0.611±0.034 | 0.226±0.061 |

## gat2-d3qn-no_host_fingerprint_quick: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.055±0.019 | 0.029±0.015 | 0.491±0.338 | 0.325±0.172 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.281±0.031 | 0.580±0.100 | 0.332±0.188 | 0.416±0.076 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.406±0.051 | 0.444±0.253 | 0.719±0.256 | 0.644±0.121 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.157±0.113 | 0.213±0.283 | 0.103±0.065 | 0.004±0.005 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.041±0.035 | 0.138±0.043 | 0.647±0.258 | 0.367±0.196 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.385±0.192 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.097±0.102 | 0.188±0.137 | 0.458±0.185 | 0.159±0.072 |

## gat2-d3qn-no_host_fingerprint_quick_nonode: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.006±0.007 | 0.038±0.012 | 0.535±0.220 | 0.229±0.104 |

## gat2-d3qn-no_host_fingerprint_quick_rel: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.264±0.181 | 0.736±0.074 | 0.376±0.280 | 0.375±0.139 |

## gat2-d3qn-no_host_fingerprint_quick_rel: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.399±0.295 | 0.911±0.084 | 0.913±0.048 | 0.727±0.064 |

## gat2-d3qn-no_host_fingerprint_quick_rel: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.249±0.228 | 0.497±0.347 | 0.351±0.184 | 0.198±0.140 |

## gat2-d3qn-no_host_fingerprint_quick_rel: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.086±0.058 | 0.216±0.058 | 0.622±0.369 | 0.515±0.256 |

## gat2-d3qn-no_host_fingerprint_quick_rel: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.748±0.120 |

## gat2-d3qn-no_host_fingerprint_quick_rel: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.109±0.090 | 0.444±0.051 | 0.499±0.068 | 0.266±0.047 |

## gat2-d3qn-no_host_fingerprint_quick_rel: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.015±0.018 | 0.046±0.011 | 0.510±0.318 | 0.286±0.158 |

## gat2-sup-block-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.006 | 0.480 | 0.874 | 0.696 |

## gat2-sup-block-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.462 | 0.620 | 0.942 | 0.591 |

## gat2-sup-block-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.016 | 0.010 | 0.658 | 0.302 |

## gat2-sup-block-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.013 | 0.010 | 0.011 |

## gat2-sup-block-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.318 |

## gat2-sup-block-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.001 | 0.002 | 0.488 | 0.228 |

## gat2-sup-block-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.001 | 0.007 | 0.006 |

## gat2-sup-inspect-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.006 | 0.480 | 0.860 | 0.655 |

## gat2-sup-inspect-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.462 | 0.620 | 0.941 | 0.553 |

## gat2-sup-inspect-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.016 | 0.010 | 0.677 | 0.243 |

## gat2-sup-inspect-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.013 | 0.009 | 0.006 |

## gat2-sup-inspect-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | - | - | - | 0.218 |

## gat2-sup-inspect-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.002 | 0.289 | 0.087 |

## gat2-sup-inspect-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| ton | 0.000 | 0.001 | 0.003 | 0.001 |

## hgb-pair-block-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.587 | 0.630 | 0.251 | 0.207 |
| ton | 0.002 | 0.476 | 0.919 | 0.486 |
| unsw | 0.303 | 0.268 | 0.189 | 0.938 |

## hgb-pair-block-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.992 | 0.949 | 0.496 | 0.149 |
| ton | 0.916 | 0.730 | 0.983 | 0.293 |
| unsw | 0.203 | 0.276 | 0.258 | 1.000 |

## hgb-pair-block-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.953 | 0.372 | 0.068 | 0.000 |
| ton | 0.121 | 0.279 | 0.842 | 0.017 |
| unsw | 0.000 | 0.000 | 0.000 | 1.000 |

## hgb-pair-block-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.111 | 0.010 | 0.916 | 0.751 |
| ton | 0.000 | 0.000 | 0.009 | 0.001 |
| unsw | 0.835 | 0.673 | 0.956 | 0.030 |

## hgb-pair-block-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.860 | - | 0.507 | 0.243 |
| ton | - | - | - | 0.000 |
| unsw | - | - | 0.480 | - |

## hgb-pair-block-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.632 | 0.278 | 0.669 | 0.165 |
| ton | 0.000 | 0.000 | 0.580 | 0.000 |
| unsw | 0.377 | 0.530 | 0.618 | 0.730 |

## hgb-pair-block-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.076 | 0.006 | 0.763 | 0.556 |
| ton | 0.000 | 0.000 | 0.007 | 0.001 |
| unsw | 0.375 | 0.246 | 0.800 | 0.024 |

## hgb-pair-block-no_host_fingerprint+flowcount: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+flowcount: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.275 |

## hgb-pair-block-no_host_fingerprint+flowcount: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.016 |

## hgb-pair-block-no_host_fingerprint+flowcount: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+flowcount: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+flowcount: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+flowcount: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+pkt_size: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+pkt_size: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.642 |

## hgb-pair-block-no_host_fingerprint+pkt_size: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.080 |

## hgb-pair-block-no_host_fingerprint+pkt_size: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+pkt_size: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+pkt_size: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+pkt_size: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+proto: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+proto: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.199 |

## hgb-pair-block-no_host_fingerprint+proto: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+proto: fpr

| source \ target | unsw |
|---|---|
| ton | 0.001 |

## hgb-pair-block-no_host_fingerprint+proto: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+proto: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+proto: collateral

| source \ target | unsw |
|---|---|
| ton | 0.001 |

## hgb-pair-block-no_host_fingerprint+retrans: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+retrans: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.283 |

## hgb-pair-block-no_host_fingerprint+retrans: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.014 |

## hgb-pair-block-no_host_fingerprint+retrans: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+retrans: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+retrans: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+retrans: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.480 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.102 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+tcp_flags: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+timing: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+timing: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.286 |

## hgb-pair-block-no_host_fingerprint+timing: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.012 |

## hgb-pair-block-no_host_fingerprint+timing: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+timing: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+timing: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+timing: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+volume: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-block-no_host_fingerprint+volume: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.247 |

## hgb-pair-block-no_host_fingerprint+volume: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.015 |

## hgb-pair-block-no_host_fingerprint+volume: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+volume: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+volume: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-block-no_host_fingerprint+volume: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint: macro_f1

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.589 | 0.596 | 0.257 | 0.314 |
| ton | 0.002 | 0.476 | 0.914 | 0.486 |
| unsw | 0.301 | 0.273 | 0.201 | 0.955 |

## hgb-pair-inspect-no_host_fingerprint: roc_auc

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.995 | 0.936 | 0.487 | 0.176 |
| ton | 0.916 | 0.730 | 0.983 | 0.293 |
| unsw | 0.242 | 0.273 | 0.228 | 1.000 |

## hgb-pair-inspect-no_host_fingerprint: tpr_at_fpr_1pct

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.965 | 0.335 | 0.102 | 0.000 |
| ton | 0.121 | 0.279 | 0.850 | 0.018 |
| unsw | 0.000 | 0.000 | 0.000 | 1.000 |

## hgb-pair-inspect-no_host_fingerprint: fpr

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.083 | 0.005 | 0.905 | 0.550 |
| ton | 0.000 | 0.000 | 0.008 | 0.000 |
| unsw | 0.828 | 0.661 | 0.923 | 0.020 |

## hgb-pair-inspect-no_host_fingerprint: unseen_detection_rate

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.857 | - | 0.463 | 0.180 |
| ton | - | - | - | 0.000 |
| unsw | - | - | 0.418 | - |

## hgb-pair-inspect-no_host_fingerprint: prevented

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.216 | 0.049 | 0.366 | 0.073 |
| ton | 0.000 | 0.000 | 0.351 | 0.000 |
| unsw | 0.137 | 0.318 | 0.323 | 0.372 |

## hgb-pair-inspect-no_host_fingerprint: collateral

| source \ target | bot | cic | ton | unsw |
|---|---|---|---|---|
| cic | 0.028 | 0.001 | 0.437 | 0.184 |
| ton | 0.000 | 0.000 | 0.003 | 0.000 |
| unsw | 0.135 | 0.128 | 0.451 | 0.009 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.275 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.016 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+flowcount: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.642 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.080 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+pkt_size: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+proto: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+proto: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.199 |

## hgb-pair-inspect-no_host_fingerprint+proto: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+proto: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+proto: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+proto: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+proto: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+retrans: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+retrans: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.283 |

## hgb-pair-inspect-no_host_fingerprint+retrans: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.014 |

## hgb-pair-inspect-no_host_fingerprint+retrans: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+retrans: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+retrans: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+retrans: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.480 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.102 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+tcp_flags: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+timing: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+timing: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.286 |

## hgb-pair-inspect-no_host_fingerprint+timing: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.012 |

## hgb-pair-inspect-no_host_fingerprint+timing: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+timing: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+timing: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+timing: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+volume: macro_f1

| source \ target | unsw |
|---|---|
| ton | 0.486 |

## hgb-pair-inspect-no_host_fingerprint+volume: roc_auc

| source \ target | unsw |
|---|---|
| ton | 0.247 |

## hgb-pair-inspect-no_host_fingerprint+volume: tpr_at_fpr_1pct

| source \ target | unsw |
|---|---|
| ton | 0.015 |

## hgb-pair-inspect-no_host_fingerprint+volume: fpr

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+volume: unseen_detection_rate

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+volume: prevented

| source \ target | unsw |
|---|---|
| ton | 0.000 |

## hgb-pair-inspect-no_host_fingerprint+volume: collateral

| source \ target | unsw |
|---|---|
| ton | 0.000 |
