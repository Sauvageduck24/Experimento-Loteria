"""
Script para probar el modelo de Reinforcement Learning entrenado.
Permite cargar un modelo pre-entrenado y hacer predicciones en nuevos datos.
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import os
import json
from typing import Dict, List, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Importar clases del sistema RL
from rl_loteria import SistemaRLLoteria, DQNAgent, LoteriaEnvironment, device

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/probar_modelo_rl.log'),
        logging.StreamHandler()
    ]
)

# Configuración de matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ProbadorModeloRL:
    """
    Clase para probar modelos de RL entrenados.
    
    Propósito: Cargar modelos pre-entrenados y evaluar su rendimiento
    en nuevos datos o en modo de demostración.
    """
    
    def __init__(self, ruta_modelo: str = "data/modelo_rl_loteria.pth", num_digitos: int = None):
        """
        Inicializa el probador de modelos.
        
        Args:
            ruta_modelo (str): Ruta al modelo entrenado
            num_digitos (int): Número de últimos dígitos a considerar (1-5). 
                              Si es None, se cargará automáticamente del modelo.
        """
        self.ruta_modelo = ruta_modelo
        self.num_digitos = num_digitos
        self.max_boletos_por_sorteo = None
        self.sistema_rl = None
        self.modelo_cargado = False
        
    def cargar_modelo(self) -> bool:
        """
        Carga el modelo entrenado.
        
        Returns:
            bool: True si se cargó correctamente
        """
        try:
            if not os.path.exists(self.ruta_modelo):
                logging.error(f"Modelo no encontrado en: {self.ruta_modelo}")
                return False
            
            # Cargar configuración del modelo si no se especificó
            if self.num_digitos is None or self.max_boletos_por_sorteo is None:
                self._cargar_configuracion_modelo()
            
            # Inicializar sistema RL con la configuración cargada
            self.sistema_rl = SistemaRLLoteria(
                max_boletos_por_sorteo=self.max_boletos_por_sorteo,
                num_digitos=self.num_digitos
            )
            
            # Preparar datos y inicializar agente
            if not self.sistema_rl.cargar_y_preparar_datos():
                return False
            
            self.sistema_rl.inicializar_agente()
            
            # Cargar modelo
            self.sistema_rl.agente.cargar_modelo(self.ruta_modelo)
            
            self.modelo_cargado = True
            logging.info("Modelo cargado exitosamente")
            return True
            
        except Exception as e:
            logging.error(f"Error cargando modelo: {e}")
            return False
    
    def _cargar_configuracion_modelo(self):
        """
        Carga la configuración del modelo desde el archivo guardado.
        """
        try:
            # Cargar solo la configuración del modelo
            checkpoint = torch.load(self.ruta_modelo, map_location='cpu')
            
            if 'configuracion' in checkpoint:
                config = checkpoint['configuracion']
                self.max_boletos_por_sorteo = config.get('max_boletos_por_sorteo', 3)
                self.num_digitos = config.get('num_digitos', 1)
                
                logging.info(f"Configuración cargada del modelo:")
                logging.info(f"  - Máximo boletos por sorteo: {self.max_boletos_por_sorteo}")
                logging.info(f"  - Número de dígitos: {self.num_digitos}")
            else:
                # Configuración por defecto si no está disponible
                self.max_boletos_por_sorteo = 3
                self.num_digitos = 1
                logging.warning("No se encontró configuración en el modelo, usando valores por defecto")
                
        except Exception as e:
            logging.error(f"Error cargando configuración del modelo: {e}")
            # Usar configuración por defecto en caso de error
            self.max_boletos_por_sorteo = 3
            self.num_digitos = 1
    
    def simular_estrategia_inteligente(self, capital_inicial: float = 1000.0, 
                                     n_simulaciones: int = 10) -> Dict:
        """
        Simula la estrategia aprendida por el agente de RL.
        
        Args:
            capital_inicial (float): Capital inicial para la simulación
            n_simulaciones (int): Número de simulaciones a realizar
            
        Returns:
            Dict: Resultados de las simulaciones
        """
        if not self.modelo_cargado:
            logging.error("Modelo no cargado")
            return {}
        
        logging.info(f"Simulando estrategia inteligente: {n_simulaciones} simulaciones")
        
        resultados_simulaciones = []
        
        # Barra de progreso para simulaciones
        pbar_sim = tqdm(range(n_simulaciones), desc="🎲 Simulando Estrategia", 
                        unit="sim", ncols=100, colour="green")
        
        for sim in pbar_sim:
            # Crear entorno de test
            entorno_test = LoteriaEnvironment(self.sistema_rl.datos_test, capital_inicial)
            
            # Ejecutar episodio
            estado = entorno_test.reset()[0]
            recompensa_total = 0
            pasos = 0
            decisiones = []
            
            # Barra de progreso para pasos de la simulación
            with tqdm(desc=f"📊 Sim {sim + 1}", unit="paso", 
                     leave=False, ncols=80, colour="blue") as pbar_pasos:
                
                while not entorno_test.episodio_terminado:
                    # Seleccionar acción usando el modelo entrenado
                    accion = self.sistema_rl.agente.actuar(estado, entrenamiento=False)
                    
                    # Validar que la acción esté dentro del rango válido
                    num_acciones_agente = (10 ** self.num_digitos) + 1
                    if not (0 <= accion < num_acciones_agente):
                        logging.warning(f"Acción fuera de rango en simulación: {accion}")
                        accion = 0  # Usar no comprar como fallback
                    
                    # Ejecutar acción
                    siguiente_estado, recompensa, terminado, _, _ = entorno_test.step(accion)
                    
                    # Registrar decisión
                    decisiones.append({
                        'paso': pasos,
                        'accion': accion,
                        'recompensa': recompensa,
                        'capital': entorno_test.capital_actual
                    })
                    
                    estado = siguiente_estado
                    recompensa_total += recompensa
                    pasos += 1
                    
                    # Actualizar barra de progreso de pasos
                    pbar_pasos.set_postfix({
                        'Capital': f"{entorno_test.capital_actual:.0f}€",
                        'Recompensa': f"{recompensa_total:.1f}"
                    })
                    pbar_pasos.update(1)
            
            # Estadísticas de la simulación
            stats_sim = entorno_test.obtener_estadisticas_episodio()
            stats_sim['simulacion'] = sim + 1
            stats_sim['recompensa_total'] = recompensa_total
            stats_sim['decisiones'] = decisiones
            
            resultados_simulaciones.append(stats_sim)
            
            # Actualizar barra de progreso principal
            pbar_sim.set_postfix({
                'ROI': f"{stats_sim['roi']:.2%}",
                'Capital': f"{stats_sim['capital_final']:.0f}€",
                'Recompensa': f"{recompensa_total:.1f}"
            })
        
        pbar_sim.close()
        
        # Calcular estadísticas agregadas
        rois = [r['roi'] for r in resultados_simulaciones]
        capitales_finales = [r['capital_final'] for r in resultados_simulaciones]
        recompensas = [r['recompensa_total'] for r in resultados_simulaciones]
        
        estadisticas_agregadas = {
            'n_simulaciones': n_simulaciones,
            'roi_promedio': np.mean(rois),
            'roi_mediana': np.median(rois),
            'roi_std': np.std(rois),
            'roi_min': np.min(rois),
            'roi_max': np.max(rois),
            'capital_promedio': np.mean(capitales_finales),
            'recompensa_promedio': np.mean(recompensas),
            'probabilidad_ganancia': sum(1 for r in rois if r > 0) / len(rois),
            'simulaciones': resultados_simulaciones
        }
        
        logging.info(f"Simulación completada - ROI promedio: {estadisticas_agregadas['roi_promedio']:.2%}")
        
        return estadisticas_agregadas
    
    def analizar_decisiones_agente(self, n_episodios: int = 5) -> Dict:
        """
        Analiza las decisiones tomadas por el agente en diferentes situaciones.
        
        Args:
            n_episodios (int): Número de episodios para analizar
            
        Returns:
            Dict: Análisis de las decisiones del agente
        """
        if not self.modelo_cargado:
            logging.error("Modelo no cargado")
            return {}
        
        logging.info(f"Analizando decisiones del agente: {n_episodios} episodios")
        
        analisis_decisiones = {
            'distribucion_acciones': {},
            'decisiones_por_capital': {},
            'decisiones_por_fecha': {},
            'patrones_decisiones': []
        }
        
        # Contadores para distribución de acciones (0=no comprar, 1-N=comprar terminaciones)
        # El agente tiene (10^num_digitos + 1) acciones posibles
        num_acciones_agente = (10 ** self.num_digitos) + 1
        acciones_totales = [0] * num_acciones_agente
        
        # Barra de progreso para análisis de decisiones
        pbar_analisis = tqdm(range(n_episodios), desc="🔍 Analizando Decisiones", 
                             unit="episodio", ncols=100, colour="yellow")
        
        for episodio in pbar_analisis:
            entorno_test = LoteriaEnvironment(self.sistema_rl.datos_test)
            estado = entorno_test.reset()[0]
            
            decisiones_episodio = []
            
            # Barra de progreso para pasos del episodio
            with tqdm(desc=f"📊 Episodio {episodio + 1}", unit="paso", 
                     leave=False, ncols=80, colour="cyan") as pbar_pasos:
                
                while not entorno_test.episodio_terminado:
                    # Obtener estado actual
                    sorteo_actual = self.sistema_rl.datos_test.iloc[entorno_test.indice_sorteo_actual]
                    fecha = pd.to_datetime(sorteo_actual['fecha'])
                    primer_premio = sorteo_actual['primer_premio_normalizado']
                    
                    # Seleccionar acción
                    accion = self.sistema_rl.agente.actuar(estado, entrenamiento=False)
                    
                    # Validar que la acción esté dentro del rango válido
                    if 0 <= accion < num_acciones_agente:
                        acciones_totales[accion] += 1
                    else:
                        logging.warning(f"Acción fuera de rango: {accion} (rango válido: 0-{num_acciones_agente-1})")
                        # Usar la acción 0 (no comprar) como fallback
                        acciones_totales[0] += 1
                        accion = 0
                    
                    # Registrar decisión con contexto
                    decision = {
                        'episodio': episodio + 1,
                        'paso': entorno_test.pasos_episodio,
                        'accion': accion,
                        'capital': entorno_test.capital_actual,
                        'fecha': fecha,
                        'primer_premio': primer_premio,
                        'ultimo_digito': primer_premio % 10,
                        'es_par': primer_premio % 2 == 0,
                        'suma_digitos': sum(int(d) for d in str(primer_premio))
                    }
                    
                    decisiones_episodio.append(decision)
                    
                    # Ejecutar acción
                    siguiente_estado, recompensa, terminado, _, _ = entorno_test.step(accion)
                    estado = siguiente_estado
                    
                    # Actualizar barra de progreso de pasos
                    pbar_pasos.set_postfix({
                        'Capital': f"{entorno_test.capital_actual:.0f}€",
                        'Acción': accion
                    })
                    pbar_pasos.update(1)
            
            # Actualizar barra de progreso principal
            pbar_analisis.set_postfix({
                'Decisiones': len(decisiones_episodio)
            })
        
        pbar_analisis.close()
        
        # Analizar distribución de acciones
        nombres_acciones = ['No comprar']
        for i in range(1, num_acciones_agente):
            if self.num_digitos == 1:
                nombres_acciones.append(f'Comprar {i-1}')
            else:
                # Para múltiples dígitos, mostrar la terminación completa
                terminacion = str(i-1).zfill(self.num_digitos)
                nombres_acciones.append(f'Comprar {terminacion}')
        
        for i, count in enumerate(acciones_totales):
            analisis_decisiones['distribucion_acciones'][nombres_acciones[i]] = count
        
        # Analizar patrones de decisiones
        todas_decisiones = []
        
        # Barra de progreso para análisis de patrones
        with tqdm(range(n_episodios), desc="📈 Analizando Patrones", 
                 unit="episodio", ncols=100, colour="magenta") as pbar_patrones:
            
            for episodio in pbar_patrones:
                entorno_test = LoteriaEnvironment(self.sistema_rl.datos_test)
                estado = entorno_test.reset()[0]
                
                while not entorno_test.episodio_terminado:
                    sorteo_actual = self.sistema_rl.datos_test.iloc[entorno_test.indice_sorteo_actual]
                    fecha = pd.to_datetime(sorteo_actual['fecha'])
                    primer_premio = sorteo_actual['primer_premio_normalizado']
                    
                    accion = self.sistema_rl.agente.actuar(estado, entrenamiento=False)
                    
                    # Validar que la acción esté dentro del rango válido
                    if not (0 <= accion < num_acciones_agente):
                        logging.warning(f"Acción fuera de rango en análisis de patrones: {accion}")
                        accion = 0  # Usar no comprar como fallback
                    
                    # Ejecutar acción
                    siguiente_estado, recompensa, terminado, _, _ = entorno_test.step(accion)
                    
                    # Registrar patrón
                    patron = {
                        'accion': accion,
                        'capital': entorno_test.capital_actual,
                        'mes': fecha.month,
                        'dia_semana': fecha.weekday(),
                        'ultimo_digito_premio': primer_premio % 10,
                        'es_par_premio': primer_premio % 2 == 0,
                        'recompensa': recompensa
                    }
                    
                    todas_decisiones.append(patron)
                    estado = siguiente_estado
                
                pbar_patrones.set_postfix({
                    'Patrones': len(todas_decisiones)
                })
        
        analisis_decisiones['patrones_decisiones'] = todas_decisiones
        
        logging.info("Análisis de decisiones completado")
        return analisis_decisiones
    
    def generar_graficas_analisis(self, estadisticas_simulacion: Dict, 
                                analisis_decisiones: Dict):
        """
        Genera gráficas de análisis del modelo.
        
        Args:
            estadisticas_simulacion (Dict): Estadísticas de simulación
            analisis_decisiones (Dict): Análisis de decisiones del agente
        """
        # Crear figura con subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Análisis del Modelo de RL - Estrategia Inteligente', fontsize=16)
        
        # 1. Distribución de ROI en simulaciones
        if 'simulaciones' in estadisticas_simulacion:
            rois = [s['roi'] for s in estadisticas_simulacion['simulaciones']]
            axes[0,0].hist(rois, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
            axes[0,0].axvline(x=estadisticas_simulacion['roi_promedio'], color='red', linestyle='--', 
                             label=f"Promedio: {estadisticas_simulacion['roi_promedio']:.2%}")
            axes[0,0].set_title('Distribución de ROI en Simulaciones')
            axes[0,0].set_xlabel('ROI')
            axes[0,0].set_ylabel('Frecuencia')
            axes[0,0].legend()
            axes[0,0].grid(True, alpha=0.3)
        
        # 2. Capital final por simulación
        if 'simulaciones' in estadisticas_simulacion:
            simulaciones = [s['simulacion'] for s in estadisticas_simulacion['simulaciones']]
            capitales = [s['capital_final'] for s in estadisticas_simulacion['simulaciones']]
            axes[0,1].bar(simulaciones, capitales, color='lightgreen', alpha=0.8)
            axes[0,1].set_title('Capital Final por Simulación')
            axes[0,1].set_xlabel('Simulación')
            axes[0,1].set_ylabel('Capital (€)')
            axes[0,1].grid(True, alpha=0.3)
        
        # 3. Distribución de acciones del agente
        if 'distribucion_acciones' in analisis_decisiones:
            digitos = list(analisis_decisiones['distribucion_acciones'].keys())
            frecuencias = list(analisis_decisiones['distribucion_acciones'].values())
            axes[0,2].bar(digitos, frecuencias, color='orange', alpha=0.8)
            axes[0,2].set_title('Distribución de Decisiones del Agente')
            axes[0,2].set_xlabel('Dígito Seleccionado')
            axes[0,2].set_ylabel('Frecuencia')
            axes[0,2].tick_params(axis='x', rotation=45)
            axes[0,2].grid(True, alpha=0.3)
        
        # 4. ROI vs Capital Inicial
        if 'simulaciones' in estadisticas_simulacion:
            capitales_iniciales = [1000] * len(estadisticas_simulacion['simulaciones'])
            rois = [s['roi'] for s in estadisticas_simulacion['simulaciones']]
            axes[1,0].scatter(capitales_iniciales, rois, alpha=0.7, color='purple')
            axes[1,0].set_title('ROI vs Capital Inicial')
            axes[1,0].set_xlabel('Capital Inicial (€)')
            axes[1,0].set_ylabel('ROI')
            axes[1,0].grid(True, alpha=0.3)
        
        # 5. Recompensa por simulación
        if 'simulaciones' in estadisticas_simulacion:
            recompensas = [s['recompensa_total'] for s in estadisticas_simulacion['simulaciones']]
            axes[1,1].plot(simulaciones, recompensas, 'b-o', alpha=0.7)
            axes[1,1].set_title('Recompensa Total por Simulación')
            axes[1,1].set_xlabel('Simulación')
            axes[1,1].set_ylabel('Recompensa')
            axes[1,1].grid(True, alpha=0.3)
        
        # 6. Resumen de métricas
        axes[1,2].axis('off')
        texto_resumen = f"""
        RESUMEN DEL MODELO DE RL
        
        Simulaciones: {estadisticas_simulacion.get('n_simulaciones', 0)}
        ROI Promedio: {estadisticas_simulacion.get('roi_promedio', 0):.2%}
        ROI Mediana: {estadisticas_simulacion.get('roi_mediana', 0):.2%}
        Desv. Estándar: {estadisticas_simulacion.get('roi_std', 0):.2%}
        Prob. Ganancia: {estadisticas_simulacion.get('probabilidad_ganancia', 0):.2%}
        Capital Promedio: {estadisticas_simulacion.get('capital_promedio', 0):,.0f}€
        """
        
        axes[1,2].text(0.1, 0.9, texto_resumen, transform=axes[1,2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        ruta_completa = os.path.join('data', 'analisis_modelo_rl_loteria.png')
        plt.savefig(ruta_completa, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info("Gráficas de análisis del modelo generadas")
    
    def generar_reporte_prueba(self, estadisticas_simulacion: Dict, 
                              analisis_decisiones: Dict) -> Dict:
        """
        Genera un reporte de la prueba del modelo.
        
        Args:
            estadisticas_simulacion (Dict): Estadísticas de simulación
            analisis_decisiones (Dict): Análisis de decisiones
            
        Returns:
            Dict: Reporte de la prueba
        """
        try:
            logging.info("Generando reporte de prueba del modelo...")
            
            reporte = {
                'fecha_prueba': datetime.now().isoformat(),
                'modelo_probado': self.ruta_modelo,
                'resumen_prueba': {
                    'n_simulaciones': estadisticas_simulacion.get('n_simulaciones', 0),
                    'roi_promedio': estadisticas_simulacion.get('roi_promedio', 0),
                    'probabilidad_ganancia': estadisticas_simulacion.get('probabilidad_ganancia', 0)
                },
                'estadisticas_detalladas': estadisticas_simulacion,
                'analisis_decisiones': analisis_decisiones,
                'conclusiones': []
            }
            
            # Generar conclusiones automáticas
            roi_promedio = estadisticas_simulacion.get('roi_promedio', 0)
            prob_ganancia = estadisticas_simulacion.get('probabilidad_ganancia', 0)
            
            if roi_promedio > 0:
                reporte['conclusiones'].append("El modelo muestra un ROI positivo en promedio")
            else:
                reporte['conclusiones'].append("El modelo muestra un ROI negativo en promedio")
            
            if prob_ganancia > 0.5:
                reporte['conclusiones'].append("El modelo gana en más del 50% de las simulaciones")
            else:
                reporte['conclusiones'].append("El modelo gana en menos del 50% de las simulaciones")
            
            # Analizar distribución de acciones
            if 'distribucion_acciones' in analisis_decisiones:
                acciones = analisis_decisiones['distribucion_acciones']
                accion_mas_frecuente = max(acciones.items(), key=lambda x: x[1])
                reporte['conclusiones'].append(f"El dígito más seleccionado es {accion_mas_frecuente[0]} ({accion_mas_frecuente[1]} veces)")
            
            # Guardar reporte
            ruta_completa = os.path.join('data', 'reporte_prueba_modelo_rl.json')
            with open(ruta_completa, 'w', encoding='utf-8') as f:
                json.dump(reporte, f, ensure_ascii=False, indent=2, default=str)
            
            logging.info("Reporte de prueba del modelo generado")
            return reporte
            
        except Exception as e:
            logging.error(f"Error generando reporte: {e}")
            return None


def main():
    """Función principal para probar el modelo de RL."""
    print("PROBADOR DE MODELO DE REINFORCEMENT LEARNING")
    print("="*60)
    print("🧠 Cargando modelo entrenado...")
    print("🎯 Analizando estrategia aprendida...")
    print("="*60)
    
    # Mostrar información del dispositivo
    import torch
    if torch.cuda.is_available():
        print(f"🚀 Usando GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 Memoria GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("💻 Usando CPU")
    print("="*60)
    
    # Configuración del sistema (se cargará automáticamente del modelo)
    print("⚙️  Configuración:")
    print("   - Se cargará automáticamente del modelo entrenado")
    print("="*60)
    
    # Inicializar probador (la configuración se cargará automáticamente)
    probador = ProbadorModeloRL()
    
    # Cargar modelo
    if not probador.cargar_modelo():
        print("❌ Error: No se pudo cargar el modelo")
        print("Asegúrate de haber entrenado el modelo primero ejecutando rl_loteria.py")
        return
    
    print("✅ Modelo cargado exitosamente")
    
    # Mostrar configuración cargada
    print(f"\n📋 Configuración del modelo:")
    print(f"   - Máximo boletos por sorteo: {probador.max_boletos_por_sorteo}")
    print(f"   - Número de dígitos: {probador.num_digitos} ({10**probador.num_digitos} terminaciones posibles)")
    print("="*60)
    
    # Barra de progreso general del proceso
    with tqdm(total=5, desc="🚀 Proceso Completo", unit="paso", ncols=100, colour="red") as pbar_general:
        
        # Simular estrategia inteligente
        pbar_general.set_description("🎲 Simulando estrategia...")
        estadisticas_simulacion = probador.simular_estrategia_inteligente(n_simulaciones=20)
        pbar_general.update(1)
        
        if not estadisticas_simulacion:
            print("❌ Error en la simulación")
            return
        
        # Analizar decisiones del agente
        pbar_general.set_description("🔍 Analizando decisiones...")
        analisis_decisiones = probador.analizar_decisiones_agente(n_episodios=10)
        pbar_general.update(1)
        
        # Generar gráficas
        pbar_general.set_description("📊 Generando gráficas...")
        probador.generar_graficas_analisis(estadisticas_simulacion, analisis_decisiones)
        pbar_general.update(1)
        
        # Generar reporte
        pbar_general.set_description("📝 Generando reporte...")
        reporte = probador.generar_reporte_prueba(estadisticas_simulacion, analisis_decisiones)
        pbar_general.update(1)
        
        # Finalizar
        pbar_general.set_description("✅ Completado")
        pbar_general.update(1)
    
    # Mostrar resultados
    print("\n🎯 RESULTADOS DE LA PRUEBA DEL MODELO:")
    print(f"Simulaciones realizadas: {estadisticas_simulacion['n_simulaciones']}")
    print(f"ROI promedio: {estadisticas_simulacion['roi_promedio']:.2%}")
    print(f"ROI mediana: {estadisticas_simulacion['roi_mediana']:.2%}")
    print(f"Probabilidad de ganancia: {estadisticas_simulacion['probabilidad_ganancia']:.2%}")
    print(f"Capital promedio final: {estadisticas_simulacion['capital_promedio']:,.0f}€")
    
    print(f"\n✅ Prueba del modelo completada!")
    print("📁 Archivos generados en carpeta 'data':")
    print("- analisis_modelo_rl_loteria.png (Gráficas de análisis)")
    print("- reporte_prueba_modelo_rl.json (Reporte de prueba)")
    print("- probar_modelo_rl.log (Log de ejecución)")


if __name__ == "__main__":
    main() 