# Ablaciones de R6 (600 pasos ≈ 15 M tokens, `--frac 0.03 --micro 5 --val-filas 1000`, RTX 4060)

BPB de la validación interna (filas finales del shard 3), media móvil de los pesos en el corte final. Δ en mBPB frente a `ab6_control` (negativo = mejor). Ruido de referencia: ~2–3 mBPB (compárese `ab6_control` con `ab6_control_s102` si se ejecutó).

| Variante | Flags | Estado | Ponderado | Δ mBPB | ES | CA | GL | EU | tok/s (entreno) | min | VRAM GB | Params | FLOPs contados |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ab_tau0 (R5, referencia) | | ok | 1,4710 | -0,4 | 1,3563 | 1,5813 | 1,4763 | 1,5848 | 20195 | 12.4 | 4.05 | 98.0 M | 2.969e17 |
| ab6_control |  | ok | 1,4714 | 0,0 | 1,3566 | 1,5818 | 1,4766 | 1,5854 | 24942 | 12.1 | 4.05 | 98.0 M | 2.969e17 |
| ab6_p1_ngram | piezas=1 | ok | 1,4651 | -6,3 | 1,3528 | 1,5726 | 1,4694 | 1,5780 | 24968 | 12.2 | 4.2 | 98.0 M | 2.969e17 |
| ab6_p2_normuon | piezas=2 lote=32 normuon=True | ok | 1,5092 | 37,8 | 1,3889 | 1,6267 | 1,5160 | 1,6255 | 24918 | 12.1 | 3.98 | 98.0 M | 2.916e17 |
| ab6_p3_forma | piezas=3 mlp=2496 capas=16 d=640 kv=5 | ok | 1,4771 | 5,7 | 1,3626 | 1,5861 | 1,4827 | 1,5916 | 24907 | 12.2 | 4.03 | 96.1 M | 2.968e17 |
| ab6_p4_pares | piezas=4 | ok | 1,4763 | 4,9 | 1,3611 | 1,5865 | 1,4815 | 1,5914 | 24907 | 12.1 | 4.09 | 99.1 M | 2.970e17 |
| ab6_p5_copia | piezas=5 | ok | 1,4769 | 5,5 | 1,3612 | 1,5872 | 1,4827 | 1,5924 | 24821 | 12.2 | 4.15 | 98.1 M | 2.975e17 |
| ab6_p6_bloque | piezas=6 | ok | 1,4659 | -5,5 | 1,3511 | 1,5746 | 1,4713 | 1,5812 | 23660 | 13.0 | 4.79 | 98.1 M | 2.971e17 |
| ab6_p7_salida | piezas=7 | ok | 1,4692 | -2,2 | 1,3539 | 1,5792 | 1,4749 | 1,5843 | 24178 | 13.4 | 4.23 | 98.0 M | 2.974e17 |
| ab6_p8_sqrt | piezas=8 bajada=sqrt cooldown=0.25 | ok | 1,4708 | -0,6 | 1,3561 | 1,5804 | 1,4762 | 1,5852 | 24982 | 12.1 | 4.05 | 98.0 M | 2.969e17 |
| ab6_todas | piezas=1,2,3,4,5,6,7,8 lote=32 bajada=sqrt cooldown=0.25 normuon=True mlp=2560 capas=16 d=640 kv=5 | ok | 1,4816 | 10,2 | 1,3659 | 1,5926 | 1,4883 | 1,5953 | 22092 | 15.2 | 4.48 | 98.7 M | 2.963e17 |
| ab6_control_s102 | semilla=102 | ok | 1,4713 | -0,1 | 1,3564 | 1,5804 | 1,4772 | 1,5860 | 24966 | 12.1 | 4.05 | 98.0 M | 2.969e17 |
| ab6_p4b_ple | piezas=4 mlp=2112 | ok | 1,4754 | 4,0 | 1,3602 | 1,5853 | 1,4803 | 1,5912 | 24469 | 13.1 | 4.27 | 98.8 M | 2.959e17 |
| ab6_r5exacto | copia_como_r5=True | ok | 1,4709 | -0,5 | 1,3562 | 1,5811 | 1,4764 | 1,5848 | 24966 | 12.2 | 4.05 | 98.0 M | 2.969e17 |
| ab6_p4b_ple_canon | piezas=4 mlp=2112 | ok | 1,4716 | 0,2 | 1,3572 | 1,5824 | 1,4767 | 1,5846 | 24493 | 12.9 | 4.27 | 98.8 M | 2.959e17 |
| ab6_p2_normuon_lote25 | normuon=True | ok | 1,4788 | 7,4 | 1,3616 | 1,5907 | 1,4840 | 1,5960 | 24280 | 12.4 | 4.05 | 98.0 M | 2.972e17 |
| ab6_p8_sqrt045 | bajada=sqrt | ok | 1,4794 | 8,0 | 1,3633 | 1,5914 | 1,4850 | 1,5940 | 24944 | 12.2 | 4.05 | 98.0 M | 2.969e17 |
| ab6_todas_ple | piezas=1,2,3,4,5,6,7,8 lote=32 bajada=sqrt cooldown=0.25 normuon=True mlp=2496 capas=16 d=640 kv=5 | ok | 1,4787 | 7,3 | 1,3637 | 1,5893 | 1,4863 | 1,5903 | 21610 | 16.9 | 4.66 | 98.5 M | 2.953e17 |
| ab6_todas_s102 | piezas=1,2,3,4,5,6,7,8 semilla=102 lote=32 bajada=sqrt cooldown=0.25 normuon=True mlp=2560 capas=16 d=640 kv=5 | ok | 1,4826 | 11,2 | 1,3668 | 1,5934 | 1,4907 | 1,5952 | 22084 | 15.3 | 4.48 | 98.7 M | 2.963e17 |
| ab6_c167 | piezas=1,6,7 | ok | 1,4501 | -21,3 | 1,3385 | 1,5561 | 1,4556 | 1,5617 | 22911 | 15.5 | 4.92 | 98.1 M | 2.977e17 |
| ab6_c16 | piezas=1,6 | ok | 1,4559 | -15,5 | 1,3439 | 1,5625 | 1,4609 | 1,5681 | 23632 | 13.9 | 4.92 | 98.1 M | 2.971e17 |
| ab6_c167_s102 | piezas=1,6,7 semilla=102 | ok | 1,4518 | -19,6 | 1,3398 | 1,5581 | 1,4579 | 1,5637 | 23007 | 14.6 | 4.92 | 98.1 M | 2.977e17 |
| ab6_c1678 | piezas=1,6,7,8 bajada=sqrt cooldown=0.25 | ok | 1,4506 | -20,8 | 1,3387 | 1,5563 | 1,4564 | 1,5628 | 23020 | 14.3 | 4.92 | 98.1 M | 2.977e17 |
| ab6_c167_ple | piezas=1,6,7 mlp=2112 | ok | 1,4485 | -22,9 | 1,3373 | 1,5542 | 1,4548 | 1,5589 | 22582 | 15.6 | 5.1 | 97.8 M | 2.965e17 |

_Generado por golfo/r6/resumir_ablaciones.py a partir de 23 carpetas._
