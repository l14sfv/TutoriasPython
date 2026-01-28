"""
Esta tutoría demuestra estas partes clave:

1. Crear un modelo de IA que predice si una autenticación es válida o inválida
2. Implementar logging para debugging y monitoreo
3. Evaluar el rendimiento del modelo con métricas de precisión
4. Manejar errores y excepciones en el proceso de validación

CONCEPTOS CLAVE:
- Machine Learning Supervisado: Entrenamos un modelo con ejemplos etiquetados
- Regresión Logística: Algoritmo que clasifica en dos categorías (válido/inválido)
- Feature Engineering: Extracción de características relevantes de los datos
- Debugging: Uso de logging para rastrear el comportamiento del sistema
- Validación: Verificación de que los datos cumplen ciertos criterios

================================================================================
"""

import logging
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import numpy as np

"""
1. logging
----------
Módulo estándar de Python para registrar eventos durante la ejecución.
¿Por qué se usa?
- Rastrear el comportamiento del modelo de IA durante predicciones
- Registrar errores y advertencias sin interrumpir la ejecución
- Debugging: Identificar qué decisiones toma el modelo y cuándo falla
- Monitoreo en producción: Mantener historial de autenticaciones
En este código:
- Configura niveles de logging (INFO, WARNING, ERROR)
- Registra cuándo se entrena el modelo
- Registra características extraídas de cada usuario
- Registra predicciones del modelo para auditoría de seguridad
- Registra errores de validación sin exponer datos sensibles
2. sklearn.linear_model.LogisticRegression
--------------------------------------------
Algoritmo de Machine Learning para clasificación binaria (dos categorías).
¿Por qué se usa?
- Clasificar autenticaciones como válidas (1) o inválidas (0)
- Es simple, rápido y tiene bajo consumo de memoria
- Proporciona probabilidades en lugar de solo predicciones binarias
- Ideal para problemas de seguridad donde se necesita interpretabilidad
- Ampliamente usado en sistemas de detección de fraude
En este código:
- Entrena con datos históricos de autenticación válidas e inválidas
- Aprende patrones: qué longitudes de usuario/contraseña son legítimas
- Predice si nuevos intentos de autenticación son válidos
- Mejora la precisión del sistema más allá de reglas simples
3. sklearn.metrics.accuracy_score
----------------------------------
Función para calcular la precisión (accuracy) de un modelo.
¿Por qué se usa?
- Evaluar qué tan bien el modelo predice en datos de prueba
- Medir porcentaje de predicciones correctas vs incorrectas
- Detectar si el modelo está aprendiendo correctamente
- Comparar rendimiento del modelo antes y después de mejoras
En este código:
- Compara predicciones del modelo vs etiquetas reales
- Muestra si el modelo generaliza bien a datos nuevos
- Ayuda a identificar si hay overfitting (memorización de datos)
4. sklearn.metrics.confusion_matrix
------------------------------------
Matriz que muestra los tipos de errores que comete el modelo.
¿Por qué se usa?
- En seguridad, los tipos de errores tienen diferente importancia
- Falsos Positivos: Usuario legítimo rechazado (frustración)
- Falsos Negativos: Atacante aceptado (riesgo de seguridad crítico)
- Optimizar la seguridad del sistema según el contexto
- Detectar si el modelo favorece un tipo de error
En este código:
- Muestra cuántos intentos válidos/inválidos predice correctamente
- Identifica qué tipo de errores comete (críticos para seguridad)
- Ayuda a ajustar el modelo para minimizar riesgos
5. sklearn.model_selection.train_test_split
---------------------------------------------
Función para dividir datos en conjuntos de entrenamiento y prueba.
¿Por qué se usa?
- Evitar que el modelo memorice datos (overfitting)
- Evaluar rendimiento en datos que el modelo nunca vio
- Simular cómo se comportará el modelo en el mundo real
- Validación correcta del modelo de Machine Learning
En este código:
- Separa 67% de datos para entrenar, 33% para prueba
- random_state=42 garantiza reproducibilidad de resultados
- X_train/X_test: características de entrada
- y_train/y_test: etiquetas reales (válido/inválido)
6. numpy as np
---------------
Librería para computación numérica y manejo eficiente de arrays.
¿Por qué se usa?
- Manejo eficiente de datos numéricos de alto rendimiento
- Operaciones matemáticas rápidas necesarias para Machine Learning
- Compatibilidad con scikit-learn (sklearn usa numpy internamente)
- Transformación y manipulación de matrices de datos
- Cálculos vectorizados más eficientes que listas de Python
En este código:
- sklearn.linear_model internamente usa numpy para cálculos
- Manejo eficiente de arrays de características [username_len, password_len, has_numbers]
- Operaciones matriciales durante el entrenamiento del modelo
- Aunque no se usa explícitamente aquí, sklearn la requiere en segundo plano
"""

# ============================================================================
# CONFIGURACIÓN DE LOGGING PARA DEBUGGING
# ============================================================================
"""
El logging es fundamental para debugging en sistemas de autenticación con IA.
Permite rastrear:
- Qué predicciones hace el modelo
- Qué errores ocurren durante la validación
- El flujo de ejecución del código

Niveles de logging:
- DEBUG: Información detallada para diagnosticar problemas
- INFO: Confirmación de que las cosas funcionan como se espera
- WARNING: Algo inesperado ocurrió, pero el programa sigue funcionando
- ERROR: El programa encontró un problema serio
- CRITICAL: Error crítico que puede causar que el programa se detenga
"""
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# ============================================================================
# 1. SIMULACIÓN DE UNA BASE DE DATOS DE USUARIOS
# ============================================================================
"""
En un sistema real, estos datos vendrían de una base de datos o API.
Para aca usamos datos simulados que representan características
de usuarios y sus intentos de autenticación.

CARACTERÍSTICAS (FEATURES) QUE EXTRAEMOS:
1. Longitud del username: Usernames muy cortos pueden ser sospechosos
2. Longitud del password: Passwords cortos son menos seguros
3. Contiene números en password: Passwords con números son más seguros

FORMATO DE DATOS:
Cada fila representa un intento de autenticación con:
[longitud_username, longitud_password, contiene_números_en_password]
donde contiene_números_en_password es 1 (Sí) o 0 (No)
"""
data = [
    [5, 8, 1],  # válido: username de 5 caracteres, password de 8 con números
    [4, 4, 0],  # inválido: username y password muy cortos, sin números
    [6, 10, 1], # válido: username de 6, password largo con números
    [3, 3, 0],  # inválido: ambos muy cortos, sin números
    [7, 6, 1],  # válido: username largo, password con números
    [5, 5, 0],  # inválido: password corto sin números
]

"""
ETIQUETAS (LABELS):
Cada etiqueta corresponde a un registro en 'data' y indica si la autenticación
fue válida (1) o inválida (0). Estas etiquetas son la "verdad" que usamos
para entrenar el modelo de IA.
"""
labels = [1, 0, 1, 0, 1, 0]  # 1 = autenticación válida, 0 = inválida

# ============================================================================
# 2. ENTRENAMIENTO DEL MODELO DE IA PARA VALIDACIÓN
# ============================================================================
"""
DIVISIÓN DE DATOS:
Dividimos nuestros datos en dos conjuntos:
- Training (entrenamiento): Para enseñar al modelo
- Testing (prueba): Para evaluar qué tan bien aprendió

test_size=0.33 significa que usamos 33% de los datos para prueba
random_state=42 garantiza resultados reproducibles
"""
X_train, X_test, y_train, y_test = train_test_split(
    data, 
    labels, 
    test_size=0.33, 
    random_state=42
)

"""
MODELO DE REGRESIÓN LOGÍSTICA:
La regresión logística es ideal para clasificación binaria (válido/inválido).
Es un algoritmo simple pero efectivo que:
- Aprende patrones de los datos de entrenamiento
- Puede predecir si nuevas autenticaciones son válidas o no
- Proporciona probabilidades de pertenencia a cada clase
"""
model = LogisticRegression()

"""
ENTRENAMIENTO:
El modelo aprende de los datos de entrenamiento (X_train, y_train).
Después de este paso, el modelo puede hacer predicciones sobre nuevos datos.
"""
logging.info("Entrenando modelo de IA para validación de autenticación...")
model.fit(X_train, y_train)
logging.info("Modelo entrenado exitosamente.")

# ============================================================================
# 3. FUNCIÓN DE VALIDACIÓN USANDO IA
# ============================================================================
def validate_auth(username, password):
    """
    Valida una autenticación usando un modelo de IA entrenado.
    
    Esta función demuestra cómo integrar IA en un sistema de autenticación:
    1. Valida que los datos de entrada no estén vacíos
    2. Extrae características relevantes (features)
    3. Usa el modelo de IA para predecir si es válida
    4. Registra información para debugging
    5. Maneja errores de forma segura
    
    Args:
        username (str): Nombre de usuario a validar
        password (str): Contraseña a validar
    
    Returns:
        bool: True si la autenticación es válida según el modelo, False en caso contrario
    
    Raises:
        ValueError: Si username o password están vacíos
        Exception: Cualquier otro error durante la validación
    """
    try:
        # ====================================================================
        # VALIDACIÓN INICIAL: Verificar que los datos no estén vacíos
        # ====================================================================
        """
        Esta es la primera capa de validación. Antes de usar IA, verificamos
        que los datos básicos estén presentes. Esto evita errores y mejora
        la seguridad del sistema.
        """
        if not username or not password:
            raise ValueError("Usuario o contraseña vacíos.")
        
        # ====================================================================
        # EXTRACCIÓN DE CARACTERÍSTICAS (FEATURE ENGINEERING)
        # ====================================================================
        """
        Convertimos los datos de entrada (username, password) en características
        numéricas que el modelo de IA puede entender. Este proceso se llama
        "feature engineering" y es crucial para el éxito del modelo.
        
        Las características deben ser las mismas que usamos para entrenar:
        1. Longitud del username
        2. Longitud del password
        3. Si el password contiene números (1) o no (0)
        """
        features = [
            len(username),  # Característica 1: Longitud del username
            len(password),  # Característica 2: Longitud del password
            int(any(char.isdigit() for char in password))  # Característica 3: ¿Tiene números?
        ]
        
        logging.info(f"Características extraídas para '{username}': {features}")
        
        # ====================================================================
        # PREDICCIÓN CON EL MODELO DE IA
        # ====================================================================
        """
        El modelo predice si la autenticación es válida (1) o inválida (0).
        El modelo analiza las características y compara con los patrones
        que aprendió durante el entrenamiento.
        """
        prediction = model.predict([features])[0]
        
        # ====================================================================
        # LOGGING PARA DEBUGGING
        # ====================================================================
        """
        Registramos la predicción para poder rastrear qué está haciendo el modelo.
        Esto es esencial para debugging porque nos permite:
        - Ver qué predicciones hace el modelo
        - Identificar patrones en las decisiones
        - Detectar cuando el modelo se comporta de forma inesperada
        """
        logging.info(
            f"Predicción del modelo para '{username}': {prediction} "
            f"(1=Válido, 0=Inválido)"
        )
        
        # ====================================================================
        # RETORNO DEL RESULTADO
        # ====================================================================
        """
        Convertimos la predicción numérica (1 o 0) en un booleano (True o False)
        para que sea más fácil de usar en el resto de la aplicación.
        """
        return prediction == 1
        
    except ValueError as ve:
        """
        Manejo específico de errores de validación. Estos son errores esperados
        que indican que el usuario proporcionó datos inválidos.
        """
        logging.warning(f"Error de validación para '{username}': {ve}")
        return False
        
    except Exception as e:
        """
        Manejo de errores inesperados. Esto captura cualquier problema que pueda
        ocurrir durante la validación (errores del modelo, problemas de formato, etc.)
        """
        logging.error(f"Error inesperado en validación para '{username}': {e}")
        return False

# ============================================================================
# 4. PRUEBA DEL SISTEMA CON CASOS DE USO REALES
# ============================================================================
"""
Probamos el sistema con diferentes casos de uso para verificar que funciona
correctamente. Esto incluye casos válidos e inválidos.
"""
print("\n" + "="*70)
print("PRUEBAS DEL SISTEMA DE VALIDACIÓN CON IA")
print("="*70)

usuarios = [
    ("juan", "clave123"),      # Caso válido: username y password razonables con números
    ("ana", "abc"),            # Caso inválido: password muy corto sin números
    ("luisito", "pass2024"),   # Caso válido: username largo, password con números
    ("eli", ""),               # Caso inválido: password vacío (error de validación)
]

print("\nResultados de validación:")
print("-" * 70)

for user, pwd in usuarios:
    resultado = validate_auth(user, pwd)
    estado = "✓ VÁLIDA" if resultado else "✗ INVÁLIDA"
    print(f"Usuario: {user:10} | Password: {pwd:10} | Autenticación: {estado}")

# ============================================================================
# 5. DEBUGGING Y ANÁLISIS DEL MODELO
# ============================================================================
"""
Esta sección demuestra cómo evaluar el rendimiento del modelo de IA.
Esto es crucial para entender si el modelo está funcionando bien y para
identificar áreas de mejora.
"""
print("\n" + "="*70)
print("ANÁLISIS Y DEBUGGING DEL MODELO DE IA")
print("="*70)

# Hacer predicciones sobre el conjunto de prueba
y_pred = model.predict(X_test)

print("\n--- Métricas de Evaluación ---")
print(f"Accuracy (Precisión): {accuracy_score(y_test, y_pred):.2%}")
print("\nExplicación de Accuracy:")
print("  - Mide qué porcentaje de predicciones fueron correctas")
print("  - 100% = todas las predicciones fueron correctas")
print("  - 0% = todas las predicciones fueron incorrectas")

print("\n--- Matriz de Confusión ---")
print(confusion_matrix(y_test, y_pred))
print("\nExplicación de la Matriz de Confusión:")
print("  [Verdaderos Negativos]  [Falsos Positivos]")
print("  [Falsos Negativos]       [Verdaderos Positivos]")
print("\n  - Verdaderos Negativos: Correctamente identificó como inválida")
print("  - Verdaderos Positivos: Correctamente identificó como válida")
print("  - Falsos Positivos: Incorrectamente identificó como válida (riesgo de seguridad)")
print("  - Falsos Negativos: Incorrectamente identificó como inválida (frustración del usuario)")
