# Declaración de los datos (DATA_STATEMENT)

Este archivo describe los datos con los que se entrenó y evaluó el modelo original (SGW) y los rivales.
- Data Card completa: `book/02_datos.md`.
- Registro de los conjuntos adicionales: `experiments/protocolo.md` §6.

## Conjunto principal: WDSD

| Campo | Valor |
|---|---|
| Nombre | WEEE Disassembly Screw Dataset (WDSD) |
| Procedencia | Visual Computing Lab, CERTH-ITI. Kalitsios et al. (2022), DOI 10.1109/ICRCV55858.2022.9953178 |
| Obtención | <https://vcl.iti.gr/dataset/weee-disassembly-screw-dataset/>: dos archivos zip, y hacen falta los dos |
| Licencia | **No declarada.** Se usa con fines académicos y no se redistribuyen las imágenes completas |
| Contenido | 945 imágenes RGB de 1280×720 de aparatos electrónicos en desensamble, con 4.398 tornillos anotados como polígonos COCO, de una sola clase |
| Partición | Agrupada por escena (744 / 93 / 108 imágenes; 14 grupos en test), heredada del E1. Hashes en `experiments/protocolo.md` §3 |
| Personas y privacidad | Las imágenes muestran aparatos sobre un banco de trabajo; el dataset no se publica con datos personales |

**Sesgos y limitaciones conocidos:**
- **Pocos tipos de aparato** y escenas de laboratorio con fondo y luz parecidos. La validez fuera de ese entorno no está probada.
- **Concentración de tornillos pequeños:** el grupo de test 6 tiene 59 de los 155 tornillos del tercil pequeño.
- **Ruido de etiqueta:** hay tornillos reales del banco de trabajo que no están anotados, en el grupo de test 9. Un modelo que los detecta cuenta falsos positivos.
- **Casi gemelos:** el 12 % de las imágenes de test tiene un casi gemelo en train (pHash, Hamming ≤ 10). El límite declarado era 5 %; se reporta y no se oculta (capítulo 2).

## Conjuntos adicionales (solo evaluación ampliada)

| Conjunto | Procedencia | Licencia | Uso |
|---|---|---|---|
| BBBC039 | Broad Bioimage Benchmark Collection (Ljosa et al., 2012) | CC0 | Núcleos en fluorescencia, partición oficial |
| NuInsSeg | Mahbod et al., *Scientific Data* 2024, Zenodo 10518968 | CC BY 4.0 | Núcleos en H&E, partición agrupada por órgano |
| MinneApple | Häni et al., 2019 (arXiv:1909.06441); réplica de AgML en Hugging Face | MIT (réplica) | Manzanas en huerto, partición agrupada por secuencia |

Se eligieron y registraron antes de descargarlos (tag `e3-conjuntos`). No se usaron para ninguna decisión de diseño.

## Datos de este repositorio

`data/` contiene solo derivados livianos:
- tablas de EDA;
- la tabla maestra;
- resultados por imagen y curvas.

`data/galeria/` contiene 8 imágenes de test de WDSD reducidas para la galería del dashboard, con sus predicciones precalculadas. Como el dataset no declara licencia, su permanencia en un repositorio público queda a criterio del equipo. Si se retiran, la galería se reemplaza por imágenes subidas por el usuario.

## Usos inadecuados

- No usar el modelo como única garantía de que un aparato está libre de tornillos. Pierde cerca de 6 de cada 10 tornillos diminutos.
- No usarlo en dominios sin validar, como otras cámaras, otros aparatos o luz industrial, sin reevaluarlo antes.
