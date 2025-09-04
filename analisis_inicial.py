"""
Script de análisis inicial para explorar los datos de lotería procesados.
Genera estadísticas descriptivas, visualizaciones y patrones principales.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import json
import logging
from datetime import datetime
import os

# Crear carpeta data si no existe
if not os.path.exists('data'):
    os.makedirs('data')

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/analisis.log'),
        logging.StreamHandler()
    ]
)

# Configuración de matplotlib para mejor visualización
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AnalizadorLoteria:
    """
    Clase para realizar análisis inicial de los datos de lotería.
    
    Propósito: Explorar patrones, generar estadísticas descriptivas
    y crear visualizaciones para entender los datos de lotería.
    """
    
    def __init__(self, archivo_datos="data/datos_loteria_limpios.csv"):
        """
        Inicializa el analizador.
        
        Args:
            archivo_datos (str): Ruta del archivo de datos limpios
        """
        self.archivo_datos = archivo_datos
        self.df = None
        self.resultados_analisis = {}
        
    def cargar_datos(self):
        """
        Carga los datos limpios para análisis.
        
        Returns:
            bool: True si se cargaron correctamente, False en caso contrario
        """
        try:
            self.df = pd.read_csv(self.archivo_datos, encoding='utf-8')
            
            # Convertir columna de fecha
            if 'fecha' in self.df.columns:
                self.df['fecha'] = pd.to_datetime(self.df['fecha'])
            
            logging.info(f"Datos cargados: {len(self.df)} registros, {len(self.df.columns)} columnas")
            return True
            
        except Exception as e:
            logging.error(f"Error cargando datos: {e}")
            return False
    
    def estadisticas_descriptivas(self):
        """
        Genera estadísticas descriptivas básicas de los datos.
        """
        try:
            logging.info("Generando estadísticas descriptivas...")
            
            # Estadísticas generales
            stats_generales = {
                'total_registros': len(self.df),
                'periodo_analisis': f"{self.df['fecha'].min().strftime('%Y-%m-%d')} a {self.df['fecha'].max().strftime('%Y-%m-%d')}",
                'total_anos': self.df['ano'].nunique(),
                'registros_por_ano': self.df['ano'].value_counts().mean()
            }
            
            # Estadísticas del primer premio
            if 'primer_premio_numero' in self.df.columns:
                primer_premio_stats = {
                    'minimo': int(self.df['primer_premio_numero'].min()),
                    'maximo': int(self.df['primer_premio_numero'].max()),
                    'promedio': round(self.df['primer_premio_numero'].mean(), 2),
                    'mediana': int(self.df['primer_premio_numero'].median()),
                    'desviacion_estandar': round(self.df['primer_premio_numero'].std(), 2)
                }
                stats_generales['primer_premio'] = primer_premio_stats
            
            # Estadísticas por año
            stats_por_ano = self.df.groupby('ano').agg({
                'primer_premio_numero': ['count', 'mean', 'std'],
                'fecha': ['min', 'max']
            }).round(2)
            
            # Convertir DataFrame con MultiIndex a diccionario serializable
            def convertir_multiindex_a_dict(df):
                """Convierte un DataFrame con MultiIndex a un diccionario serializable."""
                if df.empty:
                    return {}
                
                # Si tiene MultiIndex en columnas, convertir a formato serializable
                if isinstance(df.columns, pd.MultiIndex):
                    resultado = {}
                    for idx in df.index:
                        fila = {}
                        for col in df.columns:
                            # Convertir tupla de columna a string
                            if isinstance(col, tuple):
                                col_str = '_'.join(str(c) for c in col)
                            else:
                                col_str = str(col)
                            valor = df.loc[idx, col]
                            if pd.notna(valor):
                                if isinstance(valor, (int, float)):
                                    fila[col_str] = float(valor)
                                else:
                                    fila[col_str] = str(valor)
                            else:
                                fila[col_str] = None
                        resultado[str(idx)] = fila
                    return resultado
                else:
                    # DataFrame simple, convertir normalmente
                    return df.to_dict()
            
            self.resultados_analisis['estadisticas_generales'] = stats_generales
            self.resultados_analisis['estadisticas_por_ano'] = convertir_multiindex_a_dict(stats_por_ano)
            
            logging.info("Estadísticas descriptivas generadas")
            
        except Exception as e:
            logging.error(f"Error generando estadísticas descriptivas: {e}")
    
    def analizar_digitos(self):
        """
        Analiza la frecuencia y distribución de dígitos por posición.
        """
        try:
            logging.info("Analizando distribución de dígitos...")
            
            digitos_por_posicion = {}
            
            for pos in range(5):
                col_name = f"digito_{pos+1}"
                if col_name in self.df.columns:
                    # Frecuencia de cada dígito en esta posición
                    frecuencias = self.df[col_name].value_counts().sort_index()
                    
                    # Estadísticas de la posición
                    stats_posicion = {
                        'frecuencias': frecuencias.to_dict(),
                        'digito_mas_frecuente': int(frecuencias.idxmax()),
                        'frecuencia_maxima': int(frecuencias.max()),
                        'digito_menos_frecuente': int(frecuencias.idxmin()),
                        'frecuencia_minima': int(frecuencias.min()),
                        'distribucion_uniforme': round(frecuencias.std() / frecuencias.mean(), 3)
                    }
                    
                    digitos_por_posicion[f'posicion_{pos+1}'] = stats_posicion
            
            self.resultados_analisis['analisis_digitos'] = digitos_por_posicion
            logging.info("Análisis de dígitos completado")
            
        except Exception as e:
            logging.error(f"Error analizando dígitos: {e}")
    
    def analizar_patrones_temporales(self):
        """
        Analiza patrones temporales en los resultados de lotería.
        """
        try:
            logging.info("Analizando patrones temporales...")
            
            # Patrones por mes
            patrones_mes = self.df.groupby('mes').agg({
                'primer_premio_numero': ['count', 'mean', 'std']
            }).round(2)
            
            # Patrones por día de la semana
            patrones_dia = self.df.groupby('dia_semana').agg({
                'primer_premio_numero': ['count', 'mean', 'std']
            }).round(2)
            
            # Análisis de tendencias anuales
            tendencias_anuales = self.df.groupby('ano').agg({
                'primer_premio_numero': ['count', 'mean', 'std']
            }).round(2)
            
            # Calcular correlación entre año y número del premio
            correlacion_ano = round(
                self.df['ano'].corr(self.df['primer_premio_numero']), 3
            )
            
            # Convertir DataFrames con MultiIndex a diccionarios serializables
            def convertir_multiindex_a_dict(df):
                """Convierte un DataFrame con MultiIndex a un diccionario serializable."""
                if df.empty:
                    return {}
                
                # Si tiene MultiIndex en columnas, convertir a formato serializable
                if isinstance(df.columns, pd.MultiIndex):
                    resultado = {}
                    for idx in df.index:
                        fila = {}
                        for col in df.columns:
                            # Convertir tupla de columna a string
                            if isinstance(col, tuple):
                                col_str = '_'.join(str(c) for c in col)
                            else:
                                col_str = str(col)
                            fila[col_str] = float(df.loc[idx, col]) if pd.notna(df.loc[idx, col]) else None
                        resultado[str(idx)] = fila
                    return resultado
                else:
                    # DataFrame simple, convertir normalmente
                    return df.to_dict()
            
            patrones_temporales = {
                'por_mes': convertir_multiindex_a_dict(patrones_mes),
                'por_dia_semana': convertir_multiindex_a_dict(patrones_dia),
                'tendencias_anuales': convertir_multiindex_a_dict(tendencias_anuales),
                'correlacion_ano_premio': correlacion_ano
            }
            
            self.resultados_analisis['patrones_temporales'] = patrones_temporales
            logging.info("Análisis de patrones temporales completado")
            
        except Exception as e:
            logging.error(f"Error analizando patrones temporales: {e}")
    
    def analizar_numeros_especiales(self):
        """
        Identifica y analiza números especiales o patrones interesantes.
        """
        try:
            logging.info("Analizando números especiales...")
            
            numeros_especiales = {}
            
            if 'primer_premio_numero' in self.df.columns:
                # Números que se repiten más veces
                repeticiones = self.df['primer_premio_numero'].value_counts()
                numeros_mas_repetidos = repeticiones.head(10).to_dict()
                
                # Números que aparecen solo una vez
                numeros_unicos = repeticiones[repeticiones == 1].index.tolist()
                
                # Números capicúa (palíndromos)
                numeros_capicua = []
                for num in self.df['primer_premio_numero'].dropna():
                    num_str = str(int(num)).zfill(5)
                    if num_str == num_str[::-1]:
                        numeros_capicua.append(int(num))
                
                # Números con todos los dígitos iguales
                numeros_iguales = []
                for num in self.df['primer_premio_numero'].dropna():
                    num_str = str(int(num)).zfill(5)
                    if len(set(num_str)) == 1:
                        numeros_iguales.append(int(num))
                
                numeros_especiales = {
                    'mas_repetidos': numeros_mas_repetidos,
                    'total_unicos': len(numeros_unicos),
                    'ejemplos_unicos': numeros_unicos[:10],
                    'capicua': list(set(numeros_capicua)),
                    'todos_iguales': list(set(numeros_iguales))
                }
            
            self.resultados_analisis['numeros_especiales'] = numeros_especiales
            logging.info("Análisis de números especiales completado")
            
        except Exception as e:
            logging.error(f"Error analizando números especiales: {e}")
    
    def generar_visualizaciones(self):
        """
        Genera gráficos y visualizaciones de los datos.
        """
        try:
            logging.info("Generando visualizaciones...")
            
            # Configurar subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Análisis de Datos de Lotería Nacional Española', fontsize=16)
            
            # 1. Distribución del primer premio por año
            if 'ano' in self.df.columns and 'primer_premio_numero' in self.df.columns:
                self.df.boxplot(column='primer_premio_numero', by='ano', ax=axes[0,0])
                axes[0,0].set_title('Distribución del Primer Premio por Año')
                axes[0,0].set_xlabel('Año')
                axes[0,0].set_ylabel('Número del Premio')
                axes[0,0].tick_params(axis='x', rotation=45)
            
            # 2. Frecuencia de dígitos por posición
            if 'digito_1' in self.df.columns:
                digitos_data = []
                posiciones = []
                for pos in range(5):
                    col_name = f"digito_{pos+1}"
                    frecuencias = self.df[col_name].value_counts().sort_index()
                    digitos_data.append(frecuencias.values)
                    posiciones.append(f"Posición {pos+1}")
                
                axes[0,1].boxplot(digitos_data, labels=posiciones)
                axes[0,1].set_title('Distribución de Dígitos por Posición')
                axes[0,1].set_ylabel('Frecuencia')
            
            # 3. Histograma del primer premio
            if 'primer_premio_numero' in self.df.columns:
                axes[0,2].hist(self.df['primer_premio_numero'].dropna(), bins=50, alpha=0.7, edgecolor='black')
                axes[0,2].set_title('Distribución del Primer Premio')
                axes[0,2].set_xlabel('Número del Premio')
                axes[0,2].set_ylabel('Frecuencia')
            
            # 4. Patrones por mes
            if 'mes' in self.df.columns and 'primer_premio_numero' in self.df.columns:
                patrones_mes = self.df.groupby('mes')['primer_premio_numero'].mean()
                meses_nombres = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                               'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                axes[1,0].plot(range(1, 13), patrones_mes.values, marker='o', linewidth=2)
                axes[1,0].set_title('Promedio del Primer Premio por Mes')
                axes[1,0].set_xlabel('Mes')
                axes[1,0].set_ylabel('Promedio del Premio')
                axes[1,0].set_xticks(range(1, 13))
                axes[1,0].set_xticklabels(meses_nombres, rotation=45)
            
            # 5. Tendencia temporal
            if 'ano' in self.df.columns and 'primer_premio_numero' in self.df.columns:
                tendencia_ano = self.df.groupby('ano')['primer_premio_numero'].mean()
                axes[1,1].plot(tendencia_ano.index, tendencia_ano.values, marker='s', linewidth=2)
                axes[1,1].set_title('Tendencia del Primer Premio por Año')
                axes[1,1].set_xlabel('Año')
                axes[1,1].set_ylabel('Promedio del Premio')
                axes[1,1].tick_params(axis='x', rotation=45)
            
            # 6. Heatmap de correlación entre posiciones
            if all(f"digito_{i+1}" in self.df.columns for i in range(5)):
                digitos_cols = [f"digito_{i+1}" for i in range(5)]
                correlacion_digitos = self.df[digitos_cols].corr()
                sns.heatmap(correlacion_digitos, annot=True, cmap='coolwarm', 
                           center=0, ax=axes[1,2], cbar_kws={'label': 'Correlación'})
                axes[1,2].set_title('Correlación entre Posiciones de Dígitos')
            
            plt.tight_layout()
            ruta_completa = os.path.join('data', 'analisis_loteria_visualizaciones.png')
            plt.savefig(ruta_completa, dpi=300, bbox_inches='tight')
            plt.close()
            
            logging.info("Visualizaciones generadas y guardadas")
            
        except Exception as e:
            logging.error(f"Error generando visualizaciones: {e}")
    
    def generar_reporte(self):
        """
        Genera un reporte completo del análisis.
        """
        try:
            logging.info("Generando reporte de análisis...")
            
            # Crear reporte estructurado
            reporte = {
                'fecha_analisis': datetime.now().isoformat(),
                'archivo_analizado': self.archivo_datos,
                'resumen_ejecutivo': {
                    'total_registros': self.resultados_analisis.get('estadisticas_generales', {}).get('total_registros', 0),
                    'periodo_analisis': self.resultados_analisis.get('estadisticas_generales', {}).get('periodo_analisis', 'N/A'),
                    'hallazgos_principales': []
                },
                'analisis_detallado': self.resultados_analisis
            }
            
            # Agregar hallazgos principales
            hallazgos = []
            
            # Hallazgo 1: Rango de números
            if 'estadisticas_generales' in self.resultados_analisis:
                stats = self.resultados_analisis['estadisticas_generales']
                if 'primer_premio' in stats:
                    premio_stats = stats['primer_premio']
                    hallazgos.append(f"El primer premio varía entre {premio_stats['minimo']:05d} y {premio_stats['maximo']:05d}")
                    hallazgos.append(f"El promedio del primer premio es {premio_stats['promedio']}")
            
            # Hallazgo 2: Patrones temporales
            if 'patrones_temporales' in self.resultados_analisis:
                patrones = self.resultados_analisis['patrones_temporales']
                if 'correlacion_ano_premio' in patrones:
                    corr = patrones['correlacion_ano_premio']
                    if abs(corr) > 0.1:
                        hallazgos.append(f"Existe una correlación {'positiva' if corr > 0 else 'negativa'} entre el año y el número del premio (r={corr})")
                    else:
                        hallazgos.append("No hay correlación significativa entre el año y el número del premio")
            
            # Hallazgo 3: Dígitos más frecuentes
            if 'analisis_digitos' in self.resultados_analisis:
                digitos = self.resultados_analisis['analisis_digitos']
                for pos, stats in digitos.items():
                    if 'digito_mas_frecuente' in stats:
                        # Extraer el número de posición de la clave (ej: 'posicion_1' -> '1')
                        numero_pos = pos.split('_')[1] if '_' in pos else pos
                        hallazgos.append(f"En posición {numero_pos}, el dígito más frecuente es {stats['digito_mas_frecuente']}")
            
            reporte['resumen_ejecutivo']['hallazgos_principales'] = hallazgos
            
            # Guardar reporte
            ruta_completa = os.path.join('data', 'reporte_analisis_loteria.json')
            with open(ruta_completa, 'w', encoding='utf-8') as f:
                json.dump(reporte, f, ensure_ascii=False, indent=2, default=str)
            
            logging.info("Reporte de análisis generado")
            return reporte
            
        except Exception as e:
            logging.error(f"Error generando reporte: {e}")
            return None
    
    def ejecutar_analisis_completo(self):
        """
        Ejecuta todo el análisis de datos.
        """
        logging.info("Iniciando análisis completo de datos de lotería")
        
        if not self.cargar_datos():
            return False
        
        # Ejecutar todos los análisis
        self.estadisticas_descriptivas()
        self.analizar_digitos()
        self.analizar_patrones_temporales()
        self.analizar_numeros_especiales()
        
        # Generar visualizaciones
        self.generar_visualizaciones()
        
        # Generar reporte
        reporte = self.generar_reporte()
        
        logging.info("Análisis completo finalizado")
        return reporte is not None


def main():
    """Función principal para ejecutar el análisis."""
    analizador = AnalizadorLoteria()
    
    if analizador.ejecutar_analisis_completo():
        print(f"\nAnálisis completado exitosamente!")
        print("Archivos generados en carpeta 'data':")
        print("- data/analisis_loteria_visualizaciones.png")
        print("- data/reporte_analisis_loteria.json")
        print("- data/analisis.log")
        
        # Mostrar resumen básico
        if analizador.resultados_analisis:
            stats = analizador.resultados_analisis.get('estadisticas_generales', {})
            print(f"\nResumen:")
            print(f"- Total de registros procesados: {stats.get('total_registros', 'N/A')}")
            print(f"- Período analizado: {stats.get('periodo_analisis', 'N/A')}")
            
            if 'primer_premio' in stats:
                premio = stats['primer_premio']
                print(f"- Rango del primer premio: {premio.get('minimo', 'N/A'):05d} - {premio.get('maximo', 'N/A'):05d}")
                print(f"- Promedio del primer premio: {premio.get('promedio', 'N/A')}")
    else:
        print("Error en el análisis. Revisa el archivo data/analisis.log")


if __name__ == "__main__":
    main() 