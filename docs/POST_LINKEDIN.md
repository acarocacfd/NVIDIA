# LinkedIn draft — Spanish

**De CFD a Physics-AI: ¿podemos aproximar los campos térmicos de un data center con una red neuronal 3D?**

Durante los últimos días desarrollé **RackLab 3D**, un prototipo experimental inspirado en el ejemplo de refrigeración de data centers de NVIDIA PhysicsNeMo, utilizando simulaciones CFD públicas de NVIDIA y Wistron.

El experimento integra:

- Procesamiento de mallas VTU con más de 7,3 millones de puntos por escenario.
- Voxelización y representación volumétrica de campos térmicos y de flujo.
- Una U-Net 3D compacta en PyTorch, orientada a una Tesla T4 de Google Colab.
- Inferencia de temperatura, presión y componentes de velocidad.
- Visualización 3D en 4K, combinando cortes térmicos y flechas de flujo coloreadas por temperatura.

En la primera prueba, procesé 12 simulaciones oficiales y ejecuté 25 épocas de entrenamiento. El MSE de validación en unidades estandarizadas descendió de 0,7785 a 0,3213 (~58,7%). Es un resultado preliminar: la próxima validación debe comprobar la capacidad de generalizar ante geometrías diferentes utilizando la máscara original y wallDistance, y comparar contra un baseline.

La imagen muestra el campo CFD de referencia reconstruido desde el dataset, no una predicción de la red. Los valores se mantienen en la escala almacenada y las flechas siguen el campo vectorial disponible.

Lo que me parece especialmente interesante de **PhysicsNeMo** es la convergencia entre simulación numérica, geometría, computación acelerada y aprendizaje automático. No se trata de reemplazar CFD, sino de aprender surrogates útiles para explorar escenarios de diseño con menor coste de inferencia, siempre respaldados por validación física.

Siguiente paso: evaluar el surrogate geométrico sobre escenarios excluidos, medir latencia y conservación con datos adecuados y avanzar hacia un digital twin térmico.

🔗 https://github.com/NVIDIA/physicsnemo
🔗 https://huggingface.co/datasets/nvidia/PhysicsNeMo-Datacenter-CFD

#PhysicsAI #PhysicsNeMo #NVIDIA #CFD #DigitalTwin #DataCenter #PyTorch #ScientificMachineLearning

**Imagen para adjuntar:** la última captura 4K que generaste con flechas térmicas. Pie sugerido: “RackLab 3D — campo CFD de referencia NVIDIA/Wistron, corte del pasillo caliente; flechas a partir de U almacenado y coloreadas por T.” Añade el link del repositorio propio cuando esté publicado.
