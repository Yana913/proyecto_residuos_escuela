GUÍA DE LA APLICACIÓN
Patrones de consumo de agua, electricidad y residuos en escuelas
 
1. OBJETIVO
Explorar y analizar el consumo o gasto de recursos escolares mediante una
aplicación interactiva, para identificar perfiles de escuelas, estimar un
recurso a partir de otras variables y detectar casos de alto consumo.
 
2. INSTRUCCIONES DE EJECUCIÓN
a) Tener Python instalado y los archivos app.py, data_loader.py y modelos.py
   en la misma carpeta.
b) Abrir una terminal en esa carpeta e instalar las librerías:
   python -m pip install streamlit pandas numpy scikit-learn plotly statsmodels requests openpyxl xlrd
c) Ejecutar:
   python -m streamlit run app.py
d) En el navegador (normalmente http://localhost:8501), elegir en la barra
   lateral la fuente de datos: demostración, dataset público o archivo propio.
e) Ajustar los filtros y recorrer las pestañas. Para cerrar: Ctrl + C.
Información más detallada en "manual_usuario.txt"

3. METODOLOGÍA
- Datos: demostración sintética, dataset de escuelas estatales de Queensland
  (servicios públicos) o un archivo CSV/Excel propio.
- Preparación: mapeo de columnas, eliminación opcional de negativos y filas
  vacías, filtros y cálculo de consumo por estudiante (si hay ese dato).
- Exploración: histogramas, dispersión, correlaciones, tendencias y ranking.
- Agrupamiento: K-Means con escalado z-score o Min-Max, transformación
  logarítmica opcional y visualización con PCA.
- Regresión: lineal, Ridge, Random Forest y Gradient Boosting.
- Clasificación: regresión logística, árbol de decisión y Random Forest.
  "Alto consumo" es un valor igual o superior al percentil elegido (75 por
  defecto).
- Validación: separación en entrenamiento y prueba (75 % / 25 % por defecto).
 
4. MÉTRICAS
- Silueta: separación entre grupos (de -1 a 1; más alto es mejor).
- Inercia: compacidad de los grupos (menor es mejor, pero siempre baja al
  aumentar k).
- Varianza explicada PCA: información que conserva la gráfica en 2D.
- R²: proporción de la variación que explica la regresión (1 es ideal).
- MAE: error promedio, en las unidades del recurso.
- Exactitud: proporción de clasificaciones correctas.
- F1: equilibrio entre precisión y exhaustividad de la clase "alto".
- Matriz de confusión: aciertos y errores por clase.
 
5. CONCLUSIONES
- La aplicación permite comparar recursos y modelos sin modificar el código.
- El número de estudiantes ayuda a comparar escuelas de distinto tamaño.
- El agrupamiento permite reconocer perfiles de consumo y la clasificación
  señala escuelas que conviene revisar primero.
- Los resultados dependen de la calidad de los datos y de los filtros. Los de
  la demostración son sintéticos y no sirven para concluir sobre escuelas
  reales. Con el dataset público, los valores representan gasto, no
  necesariamente consumo físico.

Contribución de cada integrante:
Hugo: Código fuente
Yana: Reparación de bugs y recomendación de librerías