#!/usr/bin/env bash
# Tanda nocturna de ablaciones de R6 en la RTX 4060 y suspensión al terminar.
#
#   setsid nohup bash golfo/r6/ablaciones_noche.sh > resultados/ab6_tanda.log 2>&1 < /dev/null &
#
# - Formato de las ablaciones de R5: --frac 0.03 --micro 5 --val-filas 1000 (600 pasos de 25 filas = 15 M de
#   tokens; con lote 32, 468 pasos = 15 M de tokens).
# - Variantes en orden, una detrás de otra. Logs en resultados/ab6_NOMBRE.log y carpetas en resultados/ab6_NOMBRE/.
# - Si una variante falla, se apunta en resultados/ab6_estado.tsv y se sigue con la siguiente.
# - Una variante que ya tiene resumen.json no se repite (se puede relanzar la tanda tras un corte).
# - Límite de tiempo: antes de lanzar una variante se estima su duración (la mayor de las anteriores × 1,15, o
#   ESTIMACION_MIN para la primera); si no cabe antes de LIMITE_MIN se omite y se apunta. Cada variante tiene
#   además un tope duro de TOPE_MIN.
# - Al final: tabla en resultados/ablaciones_r6.md y `systemctl suspend` (SUSPENDER=0 para no suspender).
set -u -o pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
RAIZ=$(pwd)
. .venv/bin/activate

LIMITE_MIN=${LIMITE_MIN:-450}      # 7 h 30 min de ablaciones; deja margen hasta las ~8 h
TOPE_MIN=${TOPE_MIN:-50}           # una variante colgada no se come la noche
ESTIMACION_MIN=${ESTIMACION_MIN:-20}
SUSPENDER=${SUSPENDER:-1}
COMUN="--frac 0.03 --micro 5 --val-filas 1000"
ESTADO=resultados/ab6_estado.tsv

# nombre|flags. Primero el control, una por pieza y todas juntas; después, extras por prioridad (se omiten si no
# hay tiempo). Con lote 32 el microlote 5 deja una pasada de 2 filas; --micro 4 divide el lote.
VARIANTES=(
  "ab6_control|"
  "ab6_p1_ngram|--piezas 1"
  "ab6_p2_normuon|--piezas 2 --micro 4"
  "ab6_p3_forma|--piezas 3"
  "ab6_p4_pares|--piezas 4"
  "ab6_p5_copia|--piezas 5"
  "ab6_p6_bloque|--piezas 6"
  "ab6_p7_salida|--piezas 7"
  "ab6_p8_sqrt|--piezas 8"
  "ab6_todas|--piezas 1,2,3,4,5,6,7,8 --micro 4"
  # Extras
  "ab6_control_s102|--semilla 102"
  "ab6_p4b_ple|--piezas 4 --ple 48 --mlp 0"
  "ab6_r5exacto|--copia-como-r5"
  "ab6_p4b_ple_canon|--piezas 4 --ple 48 --canon --mlp 0"
  "ab6_p2_normuon_lote25|--normuon"
  "ab6_p8_sqrt045|--bajada sqrt --cooldown 0.45"
  "ab6_todas_ple|--piezas 1,2,3,4,5,6,7,8 --ple 48 --canon --micro 4"
  "ab6_todas_s102|--piezas 1,2,3,4,5,6,7,8 --micro 4 --semilla 102"
)

ahora() { date +%s; }
INICIO=$(ahora)
MAYOR=0
echo "== Tanda R6: $(date -Is) · límite ${LIMITE_MIN} min · ${#VARIANTES[@]} variantes"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
touch "$ESTADO"

for v in "${VARIANTES[@]}"; do
  nombre=${v%%|*}
  flags=${v#*|}
  if [ -f "resultados/$nombre/resumen.json" ]; then
    echo "-- $nombre: ya hecha, se salta"
    continue
  fi
  pasados=$(( ($(ahora) - INICIO) / 60 ))
  estimado=$(( MAYOR > 0 ? MAYOR * 115 / 100 + 1 : ESTIMACION_MIN ))
  if (( pasados + estimado > LIMITE_MIN )); then
    echo "-- $nombre: omitida por tiempo (${pasados} min pasados + ${estimado} estimados > ${LIMITE_MIN})"
    printf '%s\tomitida por tiempo\t%s min pasados, %s estimados\n' "$nombre" "$pasados" "$estimado" >> "$ESTADO"
    continue
  fi
  rm -rf "resultados/$nombre"   # restos de un intento incompleto
  echo "-- $nombre: $(date +%H:%M) · flags: ${flags:-(ninguno)}"
  t0=$(ahora)
  # shellcheck disable=SC2086
  timeout --signal=TERM --kill-after=60 "${TOPE_MIN}m" \
    python golfo/r6/train_r6.py --nombre "$nombre" $COMUN $flags > "resultados/$nombre.log" 2>&1
  codigo=$?
  minutos=$(( ($(ahora) - t0 + 59) / 60 ))
  (( minutos > MAYOR )) && MAYOR=$minutos
  if [ $codigo -eq 0 ] && [ -f "resultados/$nombre/resumen.json" ]; then
    echo "   ok en ${minutos} min: $(python -c "import json;r=json.load(open('resultados/$nombre/resumen.json'));print('BPB', r['bpb_ponderado'], '· tok/s', r['tokens_por_s'])")"
    printf '%s\tok\t%s min\n' "$nombre" "$minutos" >> "$ESTADO"
  else
    error=$(grep -E "Error|error|Traceback|fuera del presupuesto" "resultados/$nombre.log" | tail -1 | cut -c1-200)
    [ $codigo -eq 124 ] && error="tope de ${TOPE_MIN} min alcanzado"
    echo "   FALLO (código $codigo, ${minutos} min): $error"
    printf '%s\tfallo (código %s)\t%s\n' "$nombre" "$codigo" "${error:-ver log}" >> "$ESTADO"
  fi
  python golfo/r6/resumir_ablaciones.py > resultados/ablaciones_r6.md 2>> resultados/ab6_tanda_resumen.err || true
done

python golfo/r6/resumir_ablaciones.py > resultados/ablaciones_r6.md
echo "== Fin: $(date -Is) · $(( ($(ahora) - INICIO) / 60 )) min · tabla en resultados/ablaciones_r6.md"
if [ "$SUSPENDER" = 1 ]; then
  echo "== Suspendiendo"
  sync
  systemctl suspend || loginctl suspend || echo "No se pudo suspender"
fi
