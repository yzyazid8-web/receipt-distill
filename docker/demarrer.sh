#!/usr/bin/env bash
# Lance le moteur et l'API ; si l'un s'arrête, le conteneur s'arrête et peut être relancé.
set -uo pipefail

# le moteur n'écoute que dans le conteneur : seule l'API est exposée
/llama/llama-server -m /modele/eleve.gguf -c 4096 -np 1 -t "$THREADS" \
    --host 127.0.0.1 --port 8080 &
uvicorn --factory receipt_distill.service.api:creer_app --host 0.0.0.0 --port 8000 &

trap 'kill $(jobs -p) 2>/dev/null; wait; exit 0' TERM INT
wait -n
echo "un des deux processus s'est arrêté" >&2
kill $(jobs -p) 2>/dev/null
wait
exit 1
