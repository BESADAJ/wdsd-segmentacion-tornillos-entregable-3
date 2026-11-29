# Declaración del estándar de profundidad (E3 §2 y Apéndice A.1)

**De dónde sale este archivo.** El compromiso con el estándar quedó fijado en `experiments/protocolo.md` §1:
- tag de Git `e3-protocolo`, del 2026-11-23 a las 23:20 (hora de Colombia);
- antes de cualquier corrida final.

Este archivo se creó el 2026-11-28 solo para dejar ese compromiso en la ruta que pide el enunciado. **No cambia nada de lo fijado:** cada campo remite al texto congelado, que es la versión que cuenta (`git show e3-protocolo:experiments/protocolo.md`).

| Campo | Contenido |
|---|---|
| **Estándar** | Profundidad teórica: <br>• demostración formal de una propiedad (teorema 1, cota de Lipschitz uniforme de la similitud SGW); <br>• familia completa de contrastes; <br>• tres conjuntos adicionales; <br>• tres pruebas por contraste; <br>• potencia por contraste de al menos 0,90 |
| **Justificación** | El cómputo es una RTX 3050 de 6 GB y el plazo de 2 a 3 días. Por eso, antes de ver los resultados confirmatorios, se declararon dos desviaciones (protocolo §1): <br>• el resto del Top 10 conserva las 5 semillas del E2 (en la RTX 3060), mientras SGW, Mask R-CNN y las ablaciones tienen 10 semillas en la misma GPU; <br>• el análisis de potencia no se registró antes de las corridas finales y se reporta como exploratorio, con la diferencia mínima detectable |
| **Compromisos** | • **Rivales:** los 13 del E2 (Top 10 y los 3 modelos base) más el baseline clásico, con Holm sobre toda la familia. <br>• **Conjuntos adicionales:** BBBC039, NuInsSeg y MinneApple (tag `e3-conjuntos`, 2026-11-25, antes de descargarlos). <br>• **Propiedad a demostrar:** el teorema 1, con supuestos de cajas alineadas a los ejes y piso c > 0 (capítulo 5). <br>• **Decisión de R3:** el máximo de los p de Holm de tres pruebas (Wilcoxon, bootstrap pareado y t sobre semillas) |
| **Fecha y tag** | 2026-11-23, tag `e3-protocolo` (protocolo §1) |

**Sin relajación posterior.** La familia, las pruebas y δ = 0,20 no se cambiaron después de ver los resultados. R3 no se cumple y así se reporta (capítulo 7). El tope de calificación es 4,0, como se anticipó en el protocolo §2.
