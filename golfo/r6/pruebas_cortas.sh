#!/usr/bin/env bash
# Pruebas cortas de R6 antes de la tanda nocturna (~1 h). Logs en resultados/pr6_*.log.
set -u -o pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
. .venv/bin/activate
corre() {  # nombre, script, flags…
  local n=$1 s=$2; shift 2
  local t0=$(date +%s)
  python "$s" --nombre "$n" --val-filas 200 "$@" > "resultados/$n.log" 2>&1
  echo "$n: código $? · $(( $(date +%s) - t0 )) s"
}
echo "== $(date +%H:%M) equivalencia con R5 (40 pasos)"
corre pr6_r5 golfo/r5/train_r5.py --frac 0.002 --micro 5
corre pr6_r6exacto golfo/r6/train_r6.py --frac 0.002 --micro 5 --copia-como-r5
corre pr6_control golfo/r6/train_r6.py --frac 0.002 --micro 5
echo "== $(date +%H:%M) cada pieza (40 pasos, --micro 5)"
for p in 1 2 3 4 5 6 7 8; do
  f=0.002; [ $p = 2 ] && f=0.00256   # lote 32: 40 pasos
  corre pr6_p$p golfo/r6/train_r6.py --frac $f --micro 5 --piezas $p
done
corre pr6_p2_micro4 golfo/r6/train_r6.py --frac 0.00256 --micro 4 --piezas 2
echo "== $(date +%H:%M) todas las piezas"
corre pr6_todas golfo/r6/train_r6.py --frac 0.00256 --micro 5 --piezas 1,2,3,4,5,6,7,8
corre pr6_todas_micro4 golfo/r6/train_r6.py --frac 0.00256 --micro 4 --piezas 1,2,3,4,5,6,7,8
echo "== $(date +%H:%M) FLOPs con FlopCounterMode"
python golfo/r6/comprobar_r6.py --flops > resultados/pr6_comprobar.log 2>&1; echo "comprobar: código $?"
echo "== $(date +%H:%M) examen oficial sobre pr6_todas"
(cd repo-oficial && python evals/bpb_heldout/tools/evaluar_ejecucion.py ../resultados/pr6_todas \
   --salida ../resultados/eval-pr6_todas --model-args-extra trust_remote_code=True) > resultados/pr6_eval.log 2>&1
echo "evaluar_ejecucion: código $?"
echo "== $(date +%H:%M) fin"
