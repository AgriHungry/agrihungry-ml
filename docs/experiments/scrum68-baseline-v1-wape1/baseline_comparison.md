# scrum68-baseline-v1 — generated tables

snapshot `scrum39_20261130_market_v1`, rule `REGION_MEDIAN_V1_PROVISIONAL`, package 0.1.0. MAE in KRW per item unit; never pooled across units.

## availability lag 1 day(s)

Fitted model labels: targets <= 2025-11-29 (available at the first test origin 2025-11-30); 29928 training tasks.

Groups (item units) where model MAE < persistence on the common cohort:

| h | mean28 | med28 | seas52w | mrev |
| --- | --- | --- | --- | --- |
| 1 | 0/4 | 0/4 | 0/4 | 0/4 |
| 7 | 0/4 | 0/4 | 0/4 | 0/4 |
| 14 | 0/4 | 0/4 | 0/4 | 1/4 |
| 28 | 2/2 | 1/2 | 0/2 | 2/2 |

### apple/400-411-05/rank04/10개

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 985 | 945 (5) | 28053 | 973/985 / 736 / 721 (1.00) | 964/985 / 1479 / 1478 (2.05) | 964/985 / 1462 / 1466 (2.03) | 966/985 / 3826 / 3818 (5.30) | 964/985 / 851 / 851 (1.18) | 706 (935) / 2090 (10) |
| 7 | 965 | 898 (5) | 28268 | 929/965 / 1549 / 1514 (1.00) | 918/965 / 1754 / 1743 (1.15) | 918/965 / 1818 / 1807 (1.19) | 946/965 / 3829 / 3740 (2.47) | 917/965 / 1545 / 1541 (1.02) | 1474 (872) / 2829 (26) |
| 14 | 940 | 843 (5) | 28604 | 874/940 / 1732 / 1699 (1.00) | 868/940 / 2006 / 1921 (1.13) | 868/940 / 2087 / 2006 (1.18) | 921/940 / 3855 / 3612 (2.13) | 862/940 / 1771 / 1771 (1.04) | 1666 (813) / 2578 (30) |
| 28 | 895 | 752 (5) | 29248 | 779/895 / 2305 / 2304 (1.00) | 783/895 / 2321 / 2151 (0.93) | 783/895 / 2353 / 2175 (0.94) | 876/895 / 3938 / 3508 (1.52) | 771/895 / 2129 / 2159 (0.94) | 2191 (717) / 4620 (35) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.57% (n=945) / 2.63% (n=973) | 5.27% (n=945) / 5.27% (n=964) | 5.23% (n=945) / 5.22% (n=964) | 13.61% (n=945) / 13.70% (n=966) | 3.03% (n=945) / 3.04% (n=964) |
| 7 | 5.35% (n=898) / 5.51% (n=929) | 6.16% (n=898) / 6.21% (n=918) | 6.39% (n=898) / 6.44% (n=918) | 13.23% (n=898) / 13.70% (n=946) | 5.45% (n=898) / 5.47% (n=917) |
| 14 | 5.94% (n=843) / 6.09% (n=874) | 6.71% (n=843) / 7.04% (n=868) | 7.01% (n=843) / 7.32% (n=868) | 12.63% (n=843) / 13.79% (n=921) | 6.19% (n=843) / 6.20% (n=862) |
| 28 | 7.88% (n=752) / 7.92% (n=779) | 7.36% (n=752) / 7.99% (n=783) | 7.44% (n=752) / 8.09% (n=783) | 12.00% (n=752) / 14.06% (n=876) | 7.38% (n=752) / 7.29% (n=771) |

### cabbage/200-211-03/rank04/1포기

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 166 | 146 (5) | 3559 | 157/166 / 224 / 230 (1.00) | 148/166 / 686 / 694 (3.01) | 148/166 / 590 / 596 (2.59) | 150/166 / 1108 / 1120 (4.86) | 148/166 / 245 / 247 (1.07) | 233 (144) / 5 (2) |
| 7 | 146 | 106 (5) | 3381 | 116/146 / 488 / 405 (1.00) | 106/146 / 846 / 846 (2.09) | 106/146 / 780 / 780 (1.93) | 130/146 / 1119 / 1109 (2.74) | 106/146 / 497 / 497 (1.23) | 389 (105) / 2035 (1) |
| 14 | 121 | 56 (5) | 3049 | 66/121 / 646 / 522 (1.00) | 56/121 / 975 / 975 (1.87) | 56/121 / 1026 / 1026 (1.97) | 105/121 / 1177 / 1268 (2.43) | 56/121 / 644 / 644 (1.23) | 490 (55) / 2250 (1) |
| 28 | 111 | 0 (0) | — | 6/111 / 1602 / — | 0/111 / — / — | 0/111 / — / — | 95/111 / 1246 / — | 0/111 / — / — | — (0) / — (0) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.47% (n=146) / 6.30% (n=157) | 19.50% (n=146) / 19.27% (n=148) | 16.75% (n=146) / 16.58% (n=148) | 31.46% (n=146) / 31.30% (n=150) | 6.93% (n=146) / 6.89% (n=148) |
| 7 | 11.97% (n=106) / 14.68% (n=116) | 25.03% (n=106) / 25.03% (n=106) | 23.06% (n=106) / 23.06% (n=106) | 32.81% (n=106) / 33.67% (n=130) | 14.69% (n=106) / 14.69% (n=106) |
| 14 | 17.11% (n=56) / 21.59% (n=66) | 31.98% (n=56) / 31.98% (n=56) | 33.66% (n=56) / 33.66% (n=56) | 41.60% (n=56) / 39.61% (n=105) | 21.12% (n=56) / 21.12% (n=56) |
| 28 | — EMPTY_SAMPLE (n=0) / 58.17% (n=6) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) | — EMPTY_SAMPLE (n=0) / 44.78% (n=95) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) |

### onion/200-245-00/rank04/1kg

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1186 | 1174 (5) | 2101 | 1182/1186 / 95 / 95 (1.00) | 1186/1186 / 183 / 180 (1.89) | 1186/1186 / 184 / 180 (1.89) | 1178/1186 / 462 / 461 (4.84) | 1182/1186 / 111 / 112 (1.17) | 94 (1166) / 366 (8) |
| 7 | 1166 | 1151 (5) | 2104 | 1159/1166 / 191 / 191 (1.00) | 1166/1166 / 214 / 206 (1.08) | 1166/1166 / 216 / 209 (1.09) | 1158/1166 / 465 / 465 (2.44) | 1159/1166 / 191 / 191 (1.00) | 185 (1129) / 464 (22) |
| 14 | 1141 | 1125 (5) | 2102 | 1133/1141 / 230 / 230 (1.00) | 1141/1141 / 239 / 234 (1.02) | 1141/1141 / 245 / 239 (1.04) | 1133/1141 / 470 / 471 (2.05) | 1133/1141 / 223 / 223 (0.97) | 217 (1097) / 746 (28) |
| 28 | 1096 | 1081 (5) | 2112 | 1089/1096 / 271 / 271 (1.00) | 1096/1096 / 274 / 267 (0.99) | 1096/1096 / 276 / 270 (1.00) | 1088/1096 / 475 / 476 (1.76) | 1089/1096 / 265 / 265 (0.98) | 248 (1041) / 861 (40) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 4.54% (n=1174) / 4.51% (n=1182) | 8.56% (n=1174) / 8.73% (n=1186) | 8.57% (n=1174) / 8.77% (n=1186) | 21.96% (n=1174) / 21.99% (n=1178) | 5.31% (n=1174) / 5.29% (n=1182) |
| 7 | 9.06% (n=1151) / 9.06% (n=1159) | 9.80% (n=1151) / 10.16% (n=1166) | 9.91% (n=1151) / 10.29% (n=1166) | 22.10% (n=1151) / 22.15% (n=1158) | 9.08% (n=1151) / 9.08% (n=1159) |
| 14 | 10.93% (n=1125) / 10.93% (n=1133) | 11.11% (n=1125) / 11.35% (n=1141) | 11.38% (n=1125) / 11.63% (n=1141) | 22.41% (n=1125) / 22.34% (n=1133) | 10.60% (n=1125) / 10.58% (n=1133) |
| 28 | 12.83% (n=1081) / 12.82% (n=1089) | 12.64% (n=1081) / 12.97% (n=1096) | 12.77% (n=1081) / 13.08% (n=1096) | 22.55% (n=1081) / 22.52% (n=1088) | 12.57% (n=1081) / 12.56% (n=1089) |

### radish/200-231-03/rank04/1개

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 176 | 139 (5) | 2086 | 167/176 / 61 / 54 (1.00) | 159/176 / 242 / 227 (4.24) | 159/176 / 215 / 192 (3.59) | 143/176 / 715 / 707 (13.20) | 159/176 / 74 / 67 (1.25) | 53 (137) / 60 (2) |
| 7 | 156 | 104 (5) | 2072 | 126/156 / 165 / 121 (1.00) | 116/156 / 279 / 256 (2.12) | 116/156 / 275 / 246 (2.04) | 123/156 / 681 / 717 (5.93) | 116/156 / 195 / 152 (1.26) | 113 (97) / 223 (7) |
| 14 | 131 | 54 (5) | 2040 | 76/131 / 256 / 167 (1.00) | 66/131 / 294 / 272 (1.63) | 66/131 / 327 / 281 (1.68) | 98/131 / 559 / 705 (4.23) | 66/131 / 354 / 222 (1.33) | 154 (47) / 254 (7) |
| 28 | 105 | 0 (0) | — | 7/105 / 621 / — | 3/105 / 350 / — | 3/105 / 215 / — | 81/105 / 430 / — | 3/105 / 1191 / — | — (0) / — (0) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.57% (n=139) / 2.94% (n=167) | 10.90% (n=139) / 11.66% (n=159) | 9.22% (n=139) / 10.36% (n=159) | 33.90% (n=139) / 34.35% (n=143) | 3.20% (n=139) / 3.58% (n=159) |
| 7 | 5.83% (n=104) / 8.08% (n=126) | 12.38% (n=104) / 13.53% (n=116) | 11.87% (n=104) / 13.32% (n=116) | 34.58% (n=104) / 33.52% (n=123) | 7.36% (n=104) / 9.43% (n=116) |
| 14 | 8.18% (n=54) / 12.78% (n=76) | 13.33% (n=54) / 14.46% (n=66) | 13.76% (n=54) / 16.11% (n=66) | 34.57% (n=54) / 28.91% (n=98) | 10.86% (n=54) / 17.43% (n=66) |
| 28 | — EMPTY_SAMPLE (n=0) / 34.46% (n=7) | — EMPTY_SAMPLE (n=0) / 22.00% (n=3) | — EMPTY_SAMPLE (n=0) / 13.52% (n=3) | — EMPTY_SAMPLE (n=0) / 23.42% (n=81) | — EMPTY_SAMPLE (n=0) / 74.90% (n=3) |

## availability lag 3 day(s)

Fitted model labels: targets <= 2025-11-27 (available at the first test origin 2025-11-30); 29852 training tasks.

Groups (item units) where model MAE < persistence on the common cohort:

| h | mean28 | med28 | seas52w | mrev |
| --- | --- | --- | --- | --- |
| 1 | 0/4 | 0/4 | 0/4 | 0/4 |
| 7 | 0/4 | 0/4 | 0/4 | 1/4 |
| 14 | 0/4 | 0/4 | 0/4 | 1/4 |
| 28 | 2/2 | 2/2 | 0/2 | 2/2 |

### apple/400-411-05/rank04/10개

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 985 | 939 (5) | 28097 | 966/985 / 867 / 839 (1.00) | 958/985 / 1560 / 1561 (1.86) | 958/985 / 1547 / 1551 (1.85) | 966/985 / 3826 / 3802 (4.53) | 958/985 / 976 / 970 (1.16) | 816 (922) / 2085 (17) |
| 7 | 965 | 893 (5) | 28314 | 918/965 / 1628 / 1607 (1.00) | 915/965 / 1850 / 1810 (1.13) | 915/965 / 1913 / 1872 (1.16) | 946/965 / 3829 / 3718 (2.31) | 912/965 / 1639 / 1635 (1.02) | 1567 (861) / 2692 (32) |
| 14 | 940 | 838 (5) | 28657 | 863/940 / 1764 / 1749 (1.00) | 865/940 / 2073 / 1959 (1.12) | 865/940 / 2161 / 2048 (1.17) | 921/940 / 3855 / 3584 (2.05) | 857/940 / 1806 / 1814 (1.04) | 1722 (807) / 2473 (31) |
| 28 | 895 | 752 (5) | 29239 | 772/895 / 2324 / 2354 (1.00) | 784/895 / 2348 / 2174 (0.92) | 784/895 / 2389 / 2209 (0.94) | 876/895 / 3938 / 3517 (1.49) | 771/895 / 2147 / 2177 (0.92) | 2219 (714) / 4888 (38) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.99% (n=939) / 3.10% (n=966) | 5.56% (n=939) / 5.56% (n=958) | 5.52% (n=939) / 5.51% (n=958) | 13.53% (n=939) / 13.70% (n=966) | 3.45% (n=939) / 3.48% (n=958) |
| 7 | 5.68% (n=893) / 5.77% (n=918) | 6.39% (n=893) / 6.55% (n=915) | 6.61% (n=893) / 6.77% (n=915) | 13.13% (n=893) / 13.70% (n=946) | 5.77% (n=893) / 5.80% (n=912) |
| 14 | 6.10% (n=838) / 6.18% (n=863) | 6.83% (n=838) / 7.26% (n=865) | 7.15% (n=838) / 7.57% (n=865) | 12.51% (n=838) / 13.79% (n=921) | 6.33% (n=838) / 6.31% (n=857) |
| 28 | 8.05% (n=752) / 7.97% (n=772) | 7.43% (n=752) / 8.08% (n=784) | 7.55% (n=752) / 8.22% (n=784) | 12.03% (n=752) / 14.06% (n=876) | 7.45% (n=752) / 7.36% (n=771) |

### cabbage/200-211-03/rank04/1포기

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 166 | 140 (5) | 3579 | 154/166 / 300 / 284 (1.00) | 140/166 / 757 / 757 (2.66) | 140/166 / 640 / 640 (2.25) | 150/166 / 1108 / 1120 (3.94) | 140/166 / 301 / 301 (1.06) | 275 (137) / 735 (3) |
| 7 | 146 | 100 (5) | 3418 | 110/146 / 481 / 464 (1.00) | 100/146 / 916 / 916 (1.98) | 100/146 / 867 / 867 (1.87) | 130/146 / 1119 / 1100 (2.37) | 100/146 / 561 / 561 (1.21) | 415 (97) / 2035 (3) |
| 14 | 121 | 50 (5) | 3085 | 60/121 / 616 / 604 (1.00) | 50/121 / 1052 / 1052 (1.74) | 50/121 / 1095 / 1095 (1.81) | 105/121 / 1177 / 1298 (2.15) | 50/121 / 773 / 773 (1.28) | 499 (47) / 2250 (3) |
| 28 | 111 | 0 (0) | — | 0/111 / — / — | 0/111 / — / — | 0/111 / — / — | 95/111 / 1246 / — | 0/111 / — / — | — (0) / — (0) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.95% (n=140) / 8.45% (n=154) | 21.16% (n=140) / 21.16% (n=140) | 17.89% (n=140) / 17.89% (n=140) | 31.29% (n=140) / 31.30% (n=150) | 8.41% (n=140) / 8.41% (n=140) |
| 7 | 13.56% (n=100) / 14.29% (n=110) | 26.79% (n=100) / 26.79% (n=100) | 25.36% (n=100) / 25.36% (n=100) | 32.18% (n=100) / 33.67% (n=130) | 16.40% (n=100) / 16.40% (n=100) |
| 14 | 19.60% (n=50) / 20.21% (n=60) | 34.12% (n=50) / 34.12% (n=50) | 35.50% (n=50) / 35.50% (n=50) | 42.07% (n=50) / 39.61% (n=105) | 25.07% (n=50) / 25.07% (n=50) |
| 28 | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) | — EMPTY_SAMPLE (n=0) / 44.78% (n=95) | — EMPTY_SAMPLE (n=0) / — EMPTY_SAMPLE (n=0) |

### onion/200-245-00/rank04/1kg

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1186 | 1172 (5) | 2102 | 1180/1186 / 113 / 114 (1.00) | 1186/1186 / 192 / 186 (1.63) | 1186/1186 / 192 / 185 (1.63) | 1178/1186 / 462 / 462 (4.06) | 1180/1186 / 125 / 126 (1.11) | 110 (1158) / 444 (14) |
| 7 | 1166 | 1148 (5) | 2104 | 1156/1166 / 201 / 200 (1.00) | 1166/1166 / 222 / 213 (1.06) | 1166/1166 / 222 / 212 (1.06) | 1158/1166 / 465 / 465 (2.32) | 1156/1166 / 199 / 199 (0.99) | 194 (1122) / 488 (26) |
| 14 | 1141 | 1124 (5) | 2103 | 1132/1141 / 231 / 231 (1.00) | 1141/1141 / 244 / 237 (1.03) | 1141/1141 / 249 / 242 (1.05) | 1133/1141 / 470 / 471 (2.04) | 1132/1141 / 224 / 225 (0.97) | 218 (1096) / 751 (28) |
| 28 | 1096 | 1079 (5) | 2111 | 1087/1096 / 282 / 282 (1.00) | 1096/1096 / 279 / 272 (0.96) | 1096/1096 / 276 / 269 (0.95) | 1088/1096 / 475 / 476 (1.69) | 1087/1096 / 272 / 273 (0.97) | 259 (1037) / 861 (42) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.41% (n=1172) / 5.38% (n=1180) | 8.83% (n=1172) / 9.14% (n=1186) | 8.82% (n=1172) / 9.14% (n=1186) | 21.98% (n=1172) / 21.99% (n=1178) | 5.99% (n=1172) / 5.96% (n=1180) |
| 7 | 9.52% (n=1148) / 9.53% (n=1156) | 10.11% (n=1148) / 10.55% (n=1166) | 10.10% (n=1148) / 10.56% (n=1166) | 22.10% (n=1148) / 22.15% (n=1158) | 9.47% (n=1148) / 9.46% (n=1156) |
| 14 | 10.99% (n=1124) / 10.99% (n=1132) | 11.28% (n=1124) / 11.61% (n=1141) | 11.49% (n=1124) / 11.83% (n=1141) | 22.40% (n=1124) / 22.34% (n=1133) | 10.68% (n=1124) / 10.66% (n=1132) |
| 28 | 13.37% (n=1079) / 13.35% (n=1087) | 12.90% (n=1079) / 13.22% (n=1096) | 12.76% (n=1079) / 13.07% (n=1096) | 22.54% (n=1079) / 22.52% (n=1088) | 12.91% (n=1079) / 12.89% (n=1087) |

### radish/200-231-03/rank04/1개

| h | targets | common n (regions) | mean actual | persist cov / MAE own / MAE common (rel) | mean28 cov / MAE own / MAE common (rel) | med28 cov / MAE own / MAE common (rel) | seas52w cov / MAE own / MAE common (rel) | mrev cov / MAE own / MAE common (rel) | persist MAE same / changed market set (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 176 | 135 (5) | 2093 | 163/176 / 80 / 71 (1.00) | 152/176 / 266 / 248 (3.49) | 152/176 / 244 / 220 (3.10) | 143/176 / 715 / 712 (10.03) | 152/176 / 108 / 94 (1.33) | 71 (132) / 60 (3) |
| 7 | 156 | 100 (5) | 2086 | 119/156 / 171 / 136 (1.00) | 112/156 / 304 / 288 (2.12) | 112/156 / 299 / 272 (2.01) | 123/156 / 681 / 735 (5.42) | 112/156 / 212 / 167 (1.23) | 125 (92) / 257 (8) |
| 14 | 131 | 50 (5) | 2065 | 69/131 / 265 / 183 (1.00) | 62/131 / 319 / 305 (1.67) | 62/131 / 362 / 317 (1.73) | 98/131 / 559 / 730 (3.99) | 62/131 / 374 / 232 (1.27) | 156 (42) / 324 (8) |
| 28 | 105 | 0 (0) | — | 3/105 / 905 / — | 3/105 / 306 / — | 3/105 / 215 / — | 81/105 / 430 / — | 3/105 / 1278 / — | — (0) / — (0) |

WAPE (WAPE_V1; percent = ratio x 100 from the ratio rounded to 4 decimals). Left: common cohort (same n for all models, comparable). Right: the model's own coverage (n differs per model, not comparable across models).

| h | persist WAPE common / own | mean28 WAPE common / own | med28 WAPE common / own | seas52w WAPE common / own | mrev WAPE common / own |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.39% (n=135) / 3.87% (n=163) | 11.83% (n=135) / 12.74% (n=152) | 10.52% (n=135) / 11.71% (n=152) | 34.02% (n=135) / 34.35% (n=143) | 4.50% (n=135) / 5.17% (n=152) |
| 7 | 6.49% (n=100) / 8.33% (n=119) | 13.79% (n=100) / 14.65% (n=112) | 13.04% (n=100) / 14.42% (n=112) | 35.21% (n=100) / 33.52% (n=123) | 7.99% (n=100) / 10.22% (n=112) |
| 14 | 8.87% (n=50) / 13.13% (n=69) | 14.78% (n=50) / 15.55% (n=62) | 15.37% (n=50) / 17.65% (n=62) | 35.35% (n=50) / 28.91% (n=98) | 11.26% (n=50) / 18.25% (n=62) |
| 28 | — EMPTY_SAMPLE (n=0) / 56.92% (n=3) | — EMPTY_SAMPLE (n=0) / 19.23% (n=3) | — EMPTY_SAMPLE (n=0) / 13.52% (n=3) | — EMPTY_SAMPLE (n=0) / 23.42% (n=81) | — EMPTY_SAMPLE (n=0) / 80.37% (n=3) |
