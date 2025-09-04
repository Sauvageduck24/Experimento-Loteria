"""
Archivo de configuración para el sistema de Reinforcement Learning.
Permite configurar fácilmente los parámetros del sistema.
"""

# ============================================================================
# CONFIGURACIÓN DEL SISTEMA DE RL
# ============================================================================

# Configuración de dígitos
NUM_DIGITOS = 1  # 1=último dígito, 2=últimos 2 dígitos, 3=últimos 3 dígitos, etc.
# Rango permitido: 1-5
# - 1 dígito: 10 terminaciones (0-9) + 1 acción "no comprar" = 11 acciones totales
# - 2 dígitos: 100 terminaciones (00-99) + 1 acción "no comprar" = 101 acciones totales
# - 3 dígitos: 1000 terminaciones (000-999) + 1 acción "no comprar" = 1001 acciones totales
# - 4 dígitos: 10000 terminaciones (0000-9999) + 1 acción "no comprar" = 10001 acciones totales
# - 5 dígitos: 100000 terminaciones (00000-99999) + 1 acción "no comprar" = 100001 acciones totales

# Configuración de boletos
MAX_BOLETOS_POR_SORTEO = 3  # Máximo número de boletos que se pueden comprar por sorteo

# Configuración de capital
CAPITAL_INICIAL = 1000.0  # Capital inicial en euros

# Configuración de entrenamiento
EPISODIOS_ENTRENAMIENTO = 100  # Número de episodios para entrenar el agente
EPISODIOS_POR_EPOCH = 10  # Episodios entre validaciones

# Configuración de premios (ajustar según reglas reales de la lotería)
PREMIOS = {
    'primer_premio': 30000.0,      # Premio por número completo
    'segundo_premio': 6000.0,      # Premio por número completo
    'reintegro_base': 3.0          # Premio base por coincidencia de dígitos
}

# Configuración del agente DQN
AGENTE_CONFIG = {
    'learning_rate': 0.001,        # Tasa de aprendizaje
    'gamma': 0.95,                 # Factor de descuento
    'epsilon_inicial': 0.8,        # Exploración inicial
    'epsilon_min': 0.05,           # Mínima exploración
    'epsilon_decay': 0.99,         # Decay de exploración
    'batch_size': 32,              # Tamaño del batch
    'memory_size': 5000,           # Tamaño de la memoria
    'sincronizacion_redes': 200    # Pasos para sincronizar redes objetivo
}

# Configuración de la red neuronal
RED_CONFIG = {
    'capa_1': 128,                 # Neuronas en primera capa oculta
    'capa_2': 128,                 # Neuronas en segunda capa oculta
    'capa_3': 64,                  # Neuronas en tercera capa oculta
    'dropout': 0.2,                # Tasa de dropout
    'activation': 'relu'           # Función de activación
}

# ============================================================================
# FUNCIONES DE CONFIGURACIÓN
# ============================================================================

def obtener_configuracion():
    """
    Retorna la configuración completa del sistema.
    
    Returns:
        dict: Diccionario con toda la configuración
    """
    return {
        'num_digitos': NUM_DIGITOS,
        'max_boletos_por_sorteo': MAX_BOLETOS_POR_SORTEO,
        'capital_inicial': CAPITAL_INICIAL,
        'episodios_entrenamiento': EPISODIOS_ENTRENAMIENTO,
        'episodios_por_epoch': EPISODIOS_POR_EPOCH,
        'premios': PREMIOS,
        'agente_config': AGENTE_CONFIG,
        'red_config': RED_CONFIG
    }

def calcular_espacio_acciones():
    """
    Calcula el número total de acciones basado en la configuración de dígitos.
    
    Returns:
        int: Número total de acciones (incluyendo "no comprar")
    """
    return (10 ** NUM_DIGITOS) + 1

def mostrar_configuracion():
    """
    Muestra la configuración actual del sistema.
    """
    print("="*60)
    print("⚙️  CONFIGURACIÓN DEL SISTEMA DE RL")
    print("="*60)
    print(f"🔢 Número de dígitos: {NUM_DIGITOS}")
    print(f"📊 Espacio de acciones: {calcular_espacio_acciones()} acciones")
    print(f"   - 0: No comprar")
    print(f"   - 1-{10**NUM_DIGITOS}: Comprar terminaciones específicas")
    print(f"🎫 Máximo boletos por sorteo: {MAX_BOLETOS_POR_SORTEO}")
    print(f"💰 Capital inicial: {CAPITAL_INICIAL}€")
    print(f"🎯 Episodios de entrenamiento: {EPISODIOS_ENTRENAMIENTO}")
    print(f"📈 Episodios por epoch: {EPISODIOS_POR_EPOCH}")
    print(f"🏆 Premios configurados:")
    for premio, valor in PREMIOS.items():
        print(f"   - {premio}: {valor:,.0f}€")
    print("="*60)

def validar_configuracion():
    """
    Valida que la configuración sea correcta.
    
    Returns:
        bool: True si la configuración es válida
    """
    errores = []
    
    if not 1 <= NUM_DIGITOS <= 5:
        errores.append(f"NUM_DIGITOS debe estar entre 1 y 5, actual: {NUM_DIGITOS}")
    
    if MAX_BOLETOS_POR_SORTEO <= 0:
        errores.append(f"MAX_BOLETOS_POR_SORTEO debe ser positivo, actual: {MAX_BOLETOS_POR_SORTEO}")
    
    if CAPITAL_INICIAL <= 0:
        errores.append(f"CAPITAL_INICIAL debe ser positivo, actual: {CAPITAL_INICIAL}")
    
    if EPISODIOS_ENTRENAMIENTO <= 0:
        errores.append(f"EPISODIOS_ENTRENAMIENTO debe ser positivo, actual: {EPISODIOS_ENTRENAMIENTO}")
    
    if errores:
        print("❌ Errores en la configuración:")
        for error in errores:
            print(f"   - {error}")
        return False
    
    print("✅ Configuración válida")
    return True

if __name__ == "__main__":
    """Función principal para mostrar y validar la configuración."""
    mostrar_configuracion()
    validar_configuracion() 