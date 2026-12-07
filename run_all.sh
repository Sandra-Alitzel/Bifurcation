#!/usr/bin/env bash
# Pipeline completo. Requiere classifier.py, dynamics.py y hill.py (incluidos) en esta carpeta.
set -e
python check_classifier.py
python build_dataset.py              # -> dataset.npz        (CPU, ~15-20 min con 2 nucleos)
python train.py 60                   # -> atlas.pt           (GPU: minutos; CPU: ~30 min)
python evaluate.py                   # -> results.json, fig_latent/frontera/cuello.png
python evaluate_inverse.py 10 6 100  # -> results_inverse.json, fig_inverse.png  (CPU, ~20-30 min; opcional)
python app.py                        # http://127.0.0.1:7860
