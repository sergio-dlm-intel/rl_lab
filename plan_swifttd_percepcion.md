# Plan de Acción: Percepción Realista + SwiftTD en el Crítico
### Proyecto: Pick-and-Place sin información privilegiada (LeRobot arm, PPO propio, ManiSkill)

---

## Pregunta de investigación

> **¿Puede un crítico lineal entrenado con SwiftTD sobre features congelados de foundation models (DINOv2 + depth) igualar o superar a un crítico profundo estándar en aprendizaje de valor para manipulación — con menos cómputo, sin replay, y aprendiendo online?**

Secundaria: ¿qué features recibe más crédito (step-sizes altos) según SwiftTD — y coincide con lo que un humano consideraría relevante para la tarea? (El análisis de crédito del Apéndice C del paper, aplicado a features de DINO en vez de píxeles, sería una visualización original.)

---

## Decisiones de infraestructura (tomadas, no reabrir hasta el Peldaño 4)

| Decisión | Elección | Razón |
|---|---|---|
| Simulador | **ManiSkill (quedarse)** | Ya funciona, paraleliza, renderiza RGB-D. Cambiar de sim a mitad del proyecto = variable extra no controlada. |
| Isaac Sim | **No por ahora** | RTX 2080 = 8GB VRAM; Isaac Sim es pesado y sufrirías. Reevaluar solo si consigues mejores GPUs. |
| Genesis World | **Watchlist, no migración** | Maduró (v1.0, renderer Nyx) pero ecosistema aún joven. Anotar para el futuro; no bloquea nada de este plan. |
| SwiftTD | **Usar el paquete oficial** (`pip install SwiftTD`) | Core en C++, tres variantes. Para features de DINO (densos): `SwiftTDNonSparse`. |
| Algoritmo de control | **Tu PPO, sin tocar** | El actor no cambia en los peldaños 1-3. SwiftTD entra SOLO en el crítico. |
| GPUs | 8× RTX 2080: **simulación paralela + inferencia de DINO**, no entrenamiento de modelos grandes | 8GB c/u limita batch de backprop, pero sobra para inferencia congelada + PPO de MLPs. |

---

## Peldaño 0 — Infraestructura de evaluación (1-2 semanas, en paralelo con lo demás)

**Sin esto, los demás peldaños producen anécdotas, no datos.**

- [ ] Congelar el **protocolo de evaluación**: N episodios fijos (≥100), semillas fijas, métricas: success rate, retorno medio, pasos-hasta-éxito.
- [ ] Logging serio (wandb o tensorboard): curvas de aprendizaje con eje x en *env steps* Y en *wall-clock time* (el argumento de SwiftTD es en parte de cómputo — hay que medirlo).
- [ ] Correr el **baseline actual** (propiocepción + pose privilegiada) 3+ semillas → esta es tu cota superior de referencia. Documentar: success rate final, muestras hasta el 80% de éxito.
- [ ] *Cluster:* montar el pipeline de simulación paralela multi-GPU en ManiSkill (aquí entra tu aprendizaje de multi-GPU con propósito real). Meta: ≥8× throughput vs. tu setup actual.

**Criterio de salida:** baseline reproducido en el cluster con curvas limpias y protocolo congelado.

---

## Peldaño 1 — Percepción realista: privilegiada → DINO + depth (3-5 semanas)

**Objetivo:** misma tarea, mismo PPO, pero la observación pasa de `[proprio, pose_objeto]` a `[proprio, features_DINO(rgb), depth_features]`.

### 1a. Pipeline de features (1 semana)
- [ ] DINOv2 (ViT-S/14 o ViT-B/14 — empieza con S por VRAM) **congelado**, en inferencia.
- [ ] Decisión de agregación — **empezar con patch tokens + pooling espacial ligero** (p. ej. promedio por región 4×4), NO solo el CLS token: pick-and-place necesita información espacial y el CLS la aplasta.
- [ ] Depth: empezar simple — downsample + flatten, o un CNN pequeño entrenable. (Alternativa barata: concatenar depth como canal extra estadístico por región, alineado con el pooling de DINO.)
- [ ] Medir latencia de inferencia por frame por GPU → dimensionar cuántos envs paralelos por GPU aguantas con render + DINO en el loop.
- [ ] Cachear/perfilar: el render + encoder será tu nuevo cuello de botella, no la física.

### 1b. Entrenamiento (2-4 semanas, iterativo)
- [ ] **Intento directo:** PPO con la nueva observación. Expectativa realista: convergencia más lenta o fallo. No es derrota, es dato.
- [ ] **Plan B (probablemente necesario) — teacher-student distillation:**
  1. Teacher: tu política privilegiada ya entrenada (¡ya la tienes gratis!).
  2. Student: política con observación visual, entrenada por clonación de las acciones del teacher (DAgger o BC simple sobre rollouts del teacher).
  3. Fine-tuning del student con PPO.
  - Este es el truco estándar del campo y convierte un problema de RL duro en uno de aprendizaje supervisado + refinamiento.
- [ ] Ablación mínima: (a) solo DINO, (b) solo depth, (c) ambos → ¿qué aporta cada modalidad?

**Criterio de salida:** política visual con ≥70-80% del success rate del baseline privilegiado. Documentar el gap — ese gap ES parte de la historia.

---

## Peldaño 2 — SwiftTD en el crítico (2-4 semanas)

**Objetivo:** reemplazar el crítico MLP de PPO por un crítico lineal-sobre-features entrenado con SwiftTD, y comparar.

### 2a. Integración (1-2 semanas)
- [ ] `pip install SwiftTD` → usar `SwiftTDNonSparse` con el vector de features del Peldaño 1 (mismo input que ve el actor).
- [ ] **Punto técnico clave:** SwiftTD es online y de un flujo temporal — respeta el orden de los pasos dentro de cada episodio (traces de elegibilidad). Con envs paralelos: una instancia de SwiftTD por env (o traces por env), NO mezclar transiciones de envs distintos en un solo stream.
- [ ] **Segundo punto clave:** PPO usa GAE, que necesita V(s) para todos los estados del rollout. El crítico SwiftTD provee esas V(s) — el cambio es *quién aprende V y cómo*, el resto de PPO queda igual.
- [ ] Hiperparámetros iniciales: los defaults del repo (`eta=0.1, decay=0.999, meta_step_size=1e-3`) — el claim central del paper es justamente robustez a hiperparámetros. Ponerlo a prueba.

### 2b. Comparación (1-2 semanas)
- [ ] Crítico MLP (baseline) vs. crítico SwiftTD, mismo actor, mismas semillas:
  - Success rate final y velocidad de convergencia.
  - **Cómputo del crítico** (FLOPs / tiempo de pared) — aquí SwiftTD debería ganar por paliza.
  - Calidad del valor: error de predicción vs. retornos reales (lifetime error, como en el paper).
- [ ] **Visualización de crédito** (Apéndice C adaptado): ¿a qué features/regiones les subió el step-size SwiftTD? Mapearlo de vuelta a los patches de DINO → heatmap sobre la imagen. Si sale bien, es LA figura del proyecto.

**Criterio de salida:** tabla comparativa honesta con 3+ semillas. Cualquier resultado (mejor, igual, peor) es publicable como hallazgo si el experimento está limpio.

---

## Peldaño 3 — Escritura y cierre (1-2 semanas)

- [ ] Reporte técnico estilo workshop paper (4-6 páginas): motivación, setup, resultados, figura de crédito, limitaciones.
- [ ] Repo público limpio con README reproducible.
- [ ] Considerar: workshop de RLC/CoRL, o mínimo blog post técnico + hilo. (RLC es la comunidad natural — SwiftTD se publicó ahí.)
- [ ] **Para abril/entrevistas:** este proyecto se cuenta en 60 segundos: *"Quité la información privilegiada de mi pipeline de manipulación usando DINOv2+depth, y probé si el crítico de la escuela de Sutton (SwiftTD, online, sin replay) compite con críticos profundos. Resultado: [X]. Aquí el repo."*

---

## Peldaño 4 — Extensiones (SOLO si los peldaños 1-3 viven; esto ya es paper material)

- Step-size optimization por feature en el **actor** (extensión de SwiftTD a policy gradient — investigación nueva de verdad, no trivial).
- Genesis World: migrar la tarea y medir sim-to-sim transfer con el renderer fotorrealista.
- Más tareas de ManiSkill (peg insertion, stacking) para generalidad.

---

## Calendario realista (contexto: entrenamiento de montaña hasta fin de octubre, expedición, chamba)

| Mes | Foco | Horas realistas/semana |
|---|---|---|
| Agosto | Peldaño 0 + inicio 1a | 4-6 (noches entre semana; sábados son del cerro) |
| Septiembre | Peldaño 1 completo | 4-6 |
| Octubre (1-2 sem) | Peldaño 2a | 3-4 (taper de todo, no solo del gym) |
| Octubre (expedición) | **Nada. Montaña.** | 0 |
| Noviembre | Peldaño 2b | flexible (visita del 3-20: el proyecto espera, y está bien) |
| Diciembre-Enero | Peldaño 3 | 4-6 |

**Regla anti-sobrecarga:** este proyecto vive en horario de recreo genuino, no en sábados donados ni madrugadas robadas. Si una semana no hubo horas, no hubo — el plan no tiene deuda. Señal de alarma: si te descubres justificando quitarle tiempo al entrenamiento o al sueño "porque el proyecto lo necesita", releer la conversación sobre el miedo a lo ordinario.

---

## Riesgos y mitigaciones

| Riesgo | Probabilidad | Mitigación |
|---|---|---|
| El student visual no converge ni con distillation | Media | Reducir dificultad de la tarea (objeto fijo → aleatorio gradual); aumentar envs paralelos con el cluster |
| Render + DINO demasiado lento en 2080s | Media | ViT-S en vez de B; resolución menor; frame-skip en la percepción |
| SwiftTD-crítico inestable con la no-estacionariedad de PPO | Media-alta | Es EL hallazgo si pasa — documentarlo bien es tan valioso como que funcione. Probar: refrescar traces por rollout, bajar eta |
| Scope creep (agregar "una cosita más") | **Alta (te conozco)** | Los peldaños 4 no se tocan hasta cerrar el 3. Cero excepciones. |

---

*Un peldaño a la vez. Ablación en cada uno. El proyecto sirve a la vida, no al revés.*
