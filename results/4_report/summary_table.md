| Question | Measured as | Result |
|---|---|---|
| RQ1 accuracy | FNO-FiLM vs simulator, 1,500 held-out clips x 7 focus levels | mean / P95 / P99 abs dEPE = 1.00 / 2.66 / 16.61 nm; IoU 0.962; 91.8 % of edge sites within 2 nm (U-Net 1.74 / 5.19 nm, Gaussian baseline 13.34 / 45.87 nm, SOCS K=24 0.33 / 0.81 nm) |
| RQ1 speed | ms per clip per focus condition, CPU, batch 256 | FNO 0.74 vs NumPy reference 37.2 (50x) / uncached 87.8 (118x); batched band-limited Abbe 0.64 (ratio 0.9); SOCS K=24 0.13 |
| RQ2 unseen families | P95 abs dEPE on F3+F5 clips | FNO trained on all families 2.49 nm; size-matched S2c 2.40 nm; F1/F2/F4 only (S2) 3.46 nm |
| RQ2 focus extrapolation | P95 abs dEPE at 90 nm defocus | trained up to 90 nm 4.10 nm vs trained only up to 45 nm 23.86 nm |
| RQ3 hotspots | escape rate / false-alarm rate, PR-AUC (S1 / unseen S2) | nominal-only check misses 48.5 %; FNO surrogate + rule 3.6 % / 3.8 %, PR-AUC 0.991 / 0.989; CNN PR-AUC 0.958 / 0.603; DRC rule 0.779 / 0.903 |
| RQ4 mask correction | mean EPE to target (nm), PW-defect clips, time per clip | no OPC 11.10 (33 %); rule 8.84 (27 %); PW-aware ILT 3.30 (10 %, 0.12 s); learned OPC 4.27 (17 %, 2.5 ms, 48x faster); learned + 20 it. 3.09 |
