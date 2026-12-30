# R7 · evaluación oficial (r7_s101)

Examen BPB oficial con `lm_eval==0.4.13` sobre los cinco cortes, `max_length` 1.000 y `prefix_token_id=1`.

| Corte | Tokens | ES | CA | GL | EU | Ponderado |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| ck_010 | — | 1,0071 | 1,1267 | 1,1836 | 1,2904 | 1,1230 |
| ck_025 | — | 0,9434 | 1,0500 | 1,1065 | 1,2013 | 1,0489 |
| ck_050 | — | 0,9155 | 1,0144 | 1,0699 | 1,1677 | 1,0166 |
| ck_075 | — | 0,8876 | 0,9817 | 1,0365 | 1,1282 | 0,9843 |
| **ck_100** | **1.899.936.000** | **0,8655** | **0,9537** | **1,0095** | **1,0976** | **0,9584** |

## Validación interna durante el entrenamiento

Últimas 2.000 filas del shard 3, nunca el examen.

| Corte | Paso | R7 | R5 | Diferencia |
|---|---:|---:|---:|---:|
| ck_010 | 1.979 | 1,1074 | 1,2391 | −132 mBPB |
| ck_025 | 4.947 | 1,0362 | 1,1536 | −117 mBPB |
| ck_050 | 9.895 | 1,0050 | 1,1144 | −109 mBPB |
| ck_075 | 14.843 | 0,9735 | 1,0748 | −101 mBPB |
| ck_100 | 19.791 | 0,9478 | 1,0296 | −82 mBPB |

Entrenamiento en una A100 de 40 GB de Colab: 9.604 s (2 h 40 min), unos 205.000 tokens por segundo, 24 GB de memoria, lote 96 con micro-lote 48.
