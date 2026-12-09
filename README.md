# Atlas latente de diagramas de bifurcación (I1-FFL, BarA/SirA–HilD–HilE)

Proyecto de modelos generativos. El objeto generado es el **diagrama de bifurcación** (equilibrios estables/inestables vs ε∈[0,1500]).
Basado en Szep, Csikász-Nagy & Dalchau, *Parameter Inference with Bifurcation Diagrams* (NeurIPS 2021, arXiv:2106.04243).

![Foto proyecto](Bifurcation/imagen_b.jpeg)


## Idea
- **VAE multimodal**: diagrama 2×64×64 → z (16-D) → diagrama, θ (14 parámetros), zona (Equilibrio/Isola/Hongo/Multiestabilidad/Otro), ancho de Isola, cuello de Hongo.
- **Alineación contrastiva (InfoNCE)** entre el codificador de diagramas y un codificador de θ.
- **Prior condicional p(z | D)**: D = ubicaciones de bifurcación deseadas (hasta 6). Sirve para "describir" un diagrama y obtener θ candidatos.
- **Refinamiento tipo Dalchau** (bifurcation_cost.py, inverse_design.py): costo E(θ,D) − (|D|−|P|)·log Ψ(θ), con gradientes por teorema de función implícita sobre los pliegues (sin derivar a través del solver), Adam en log-espacio, multi-start.
- **Controles creativos**: zona, temperatura, semilla, interpolación latente (vs. lineal en θ), aritmética latente (H + α(I−H)), direcciones de ancho/cuello, propuesta condicionada a D.

## Archivos
classifier.py, dynamics.py, hill.py. Adaptador: my_classifier.py (contrato en sim.py). check_classifier.py valida el contrato.
build_dataset.py → dataset.npz; train.py → atlas.pt; evaluate.py, evaluate_inverse.py; app.py (Gradio, 7 pestañas); colab_train.ipynb.

## Flujo
1. En Colab abre train.ipynb, cambia REPO_URL, ejecuta todo. Guarda atlas.pt y dataset.npz en Drive.
3. Local: pip install -r requirements.txt, copia ambos archivos a la carpeta y python app.py (http://127.0.0.1:7860).
Sin atlas.pt la app avisa y las pestañas del modelo no funcionan.

## Evaluación 
- **Métrica única de diseño inverso:** el θ final de cada método se valida con el clasificador (mismo nº de bifurcaciones y error ≤ 15 ε). Se reporta aparte el criterio interno del optimizador.
- **Estadística:** IC de Wilson 95 %, prueba de signos apareada, subconjuntos *todas / consistentes / lejanas* (auditoría de fuga: tareas lejos de todo θ de entrenamiento). Tareas solo de validación.
- **Reproducción de diagrama** (evaluate.py): en lugar de R²(θ) (no identificable), mide si el θ decodificado reproduce zona y ubicaciones de bifurcación según el clasificador.
- Caminos H→I con 200 pares y IC bootstrap de la diferencia latente−recta.
- inverse_design.py: se guarda el θ del primer éxito y el momentum de Adam ya no mueve los inicios congelados.
- Multiestabilidad sigue siendo la zona más difícil (el buscador de pliegues es el eslabón débil); el JSON reporta cuántas tareas son consistentes.

## Robustez en Colab (v3)
- train.py --require-gpu aborta si no hay CUDA; el notebook también lo comprueba en la celda 1.
- Reanudable: build_dataset.py (por rondas, dataset_partial.npz), train.py (cada 2 épocas, train_ckpt.pt), evaluate_inverse.py (por tarea, inverse_tasks.jsonl). --fresh ignora el parcial.
- Preprocesado único model.smooth_diagram en entrenamiento e inferencia (corrige un desajuste que degradaba evaluate.py).
