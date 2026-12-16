# Ensamblaje con HyperFEMKernels frente a Gridap

15-dic-2026. Viga Q2 de 540 000 GDL (144×12×12 celdas), portátil en perfil `performance`, 1 hilo por rank,
HyperFEMKernels 0.3.1. Barridos: `strong_q2_beam` 20261215-154713, `strong_q2_beam_kernels` 20261215-155601,
`strong_q2_beam_kernels_general` 20261215-160611 (sin los atajos para celdas iguales o afines).

## Cómo se reparte
Cada rank ensambla sus celdas propias y la capa fantasma, y se queda con sus filas, que así salen completas sin enviar
nada. El precio son las celdas repetidas: con 12 rebanadas de 12 celdas de grosor, hasta un 17 % más. Lo hace
[HyperFEMKernelsGridapDistributedExt](../packages/HyperFEMKernelsGridapDistributedExt/README.md), cuyos tests comprueban
que la matriz y el vector son los de Gridap.

Los tres barridos son anteriores a ese paquete: usaban una primera versión con el mismo reparto. Con el paquete, el
primer ensamblaje tarda casi lo mismo (5,86 s con p = 1 y 2,18 s con p = 4, una ejecución de cada).

## Primer ensamblaje [s]
| p | Gridap | Kernels | Kernels, celdas generales |
|---|---|---|---|
| 1 | 7,42 | 5,76 | 6,84 |
| 4 | 2,93 | 2,14 | 2,48 |
| 12 | 1,79 | 1,54 | 1,72 |

Con los siete valores de p, entre 14 % y 31 % menos tiempo (3–20 % sin atajos). Integrar es una parte pequeña: con p = 1, 0,17 s (1,28 s
sin atajos) de 5,76 s. Domina construir el operador y el patrón disperso (4,3 s). En el tiempo total de la
simulación apenas se nota, porque el ensamblaje es el 12 % con p = 1.

## Reensamblaje de la matriz [s]
Sobre una matriz ya creada, que es lo que se repite en cada iteración de Newton. Mejor de 3, medido aparte con
la misma malla y el paquete actual.

| p | Gridap | Kernels | Kernels, celdas generales |
|---|---|---|---|
| 1 | 3,13 | 0,25 (×13) | 1,36 (×2,3) |
| 4 | 0,96 | 0,09 (×10) | 0,40 (×2,4) |
| 12 | 0,89 | 0,08 (×11) | 0,25 (×3,6) |

Cambiar los coeficientes con `update` cuesta 2–4 ms.

## Memoria
Tras el ensamblaje, sumando ranks: 8,5 → 6,4 GiB con p = 1 y 25,4 → 23,3 GiB con p = 12 (unos 2 GiB menos). El **pico no
mejora** en general (13,4 GiB con p = 1 en los dos casos; con p = 12, 33,2 frente a 31,5), porque lo marca la
construcción de GAMG, no el ensamblaje.

Con el paquete, en una ejecución de cada: tras el ensamblaje, 5,7 GiB con p = 1 y 10,5 con p = 4 (antes, 6,4 y 11,5); pico,
13,5 y 20,7 GiB (antes, 13,4 y 19,6).

## Límites de la comparación
- Las «celdas generales» solo quitan los atajos a los kernels. Gridap conserva los suyos en la malla cartesiana,
  así que en una malla distorsionada de verdad la ventaja de los kernels podría ser mayor. No se ha medido.
- El problema es lineal y con un material sencillo, probablemente un caso poco favorable para los kernels.
- No se han probado los hilos (MPI × hilos).

## Fallo de Gridap en el contorno de mallas con `map`
En Gridap 0.20.12, `CartesianDiscreteModel(...; map=f)` mide mal las caras del contorno: un área de 1,047 sale
1,0235, sin aviso (la guía de HyperFEMKernels ya lo documenta). Afecta a cargas y reacciones en esas caras; el volumen sale bien. Solución: envolver el modelo
en `UnstructuredDiscreteModel`. La viga no usa `map`.
