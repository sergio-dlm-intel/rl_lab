# Guía de desarrollo — Peldaño 0: Infraestructura de evaluación

> Companion operativo de `plan_swifttd_percepcion.md`.
> **Alcance de esta guía:** todo el Peldaño 0 **excepto** el pipeline multi-GPU en cluster
> (bullet de simulación paralela). Ese punto queda pospuesto explícitamente y no bloquea nada
> de lo de abajo — el baseline se reproduce en un solo GPU por ahora.

---

## Por qué este peldaño primero

El Peldaño 0 no produce ningún resultado científico: produce el **instrumento de medición** que
usarán los Peldaños 1 y 2. Si el protocolo de evaluación no está congelado *antes* de tocar la
percepción o el crítico, cada comparación posterior mezcla dos cambios (el que te interesa + un
cambio silencioso en cómo mides) y el experimento deja de ser interpretable.

**Regla de oro:** los números que definas aquí (N de episodios, semillas de evaluación, definición
de cada métrica) se congelan y **no se vuelven a tocar** hasta el Peldaño 4. Los Peldaños 1 y 2
importan el mismo módulo de evaluación, sin excepción.

---

## Estado actual del repo (auditoría)

| Componente | Archivo | Estado | Brecha para Peldaño 0 |
|---|---|---|---|
| Entrenamiento baseline privilegiado | `scripts/train_ppo_maniskill.py` | ✅ funciona (`obs_mode="state"` = proprio + pose privilegiada) | Semilla hardcodeada; curvas indexadas por iteración |
| Eval en entrenamiento | `evaluate_policy()` en el mismo script | ⚠️ corre ~8 episodios (nº variable) | No es un protocolo fijo de ≥100 |
| Eval standalone | `scripts/eval_ppo_maniskill.py` | ⚠️ secuencial (num_envs=1), default 20 ep | Lento; sin steps-to-success; sin ≥100 fijo |
| Config | `src/ex3_ppo_config.py` → `PPO_MANISKILL_PARAMETERS` | ✅ | `seed` fijo=42, sin CLI |
| Logging | TensorBoard en `train_ppo_maniskill.py` | ⚠️ escalares indexados por `iteration` | Sin eje de env-steps ni de wall-clock |
| Checkpoint de referencia | `logs/ppo_maniskill/26_07_16_19_38_32_model/iter_10000.pt` | existe | Una sola semilla, sin protocolo congelado |

Traducción: la infra base ya está; lo que falta es **congelar la medición** y **poder correr 3 semillas
comparables con curvas limpias en dos ejes (env-steps y wall-clock)**.

---

## Criterio de salida (del plan, sin cambios)

> Baseline reproducido con curvas limpias y protocolo congelado.

Operacionalizado en 4 entregables concretos:

- **E1.** Módulo de evaluación congelado (importable, determinista, ≥100 episodios).
- **E2.** Logging en doble eje: env-steps **y** wall-clock; escalares comparables entre semillas.
- **E3.** Baseline privilegiado corrido con **≥3 semillas** hasta convergencia.
- **E4.** `PROTOCOL.md` + tabla de referencia llenada (cota superior del proyecto).

---

## Tareas

### T0.1 — Congelar el protocolo de evaluación *(el corazón del peldaño)*

**Objetivo:** una única función de evaluación, determinista, que los tres peldaños compartan.

Crear `rl/evaluation.py` con algo como:

```python
def evaluate(agent, eval_env, n_episodes, seed_base, num_envs):
    """
    Corre EXACTAMENTE n_episodes en envs paralelos con semillas fijas.
    Devuelve un dict con arrays por-episodio (no solo medias) para poder
    calcular intervalos de confianza después.
    Métricas: success_rate, mean_return, steps_to_success (solo sobre éxitos).
    """
```

Decisiones a congelar aquí y escribir en `PROTOCOL.md`:

- **N = 100 episodios** como mínimo (usa 128 si quieres que sea múltiplo de num_eval_envs).
- **Semillas de eval separadas del entrenamiento.** Reserva un rango que NUNCA se use para train
  (p. ej. `EVAL_SEED_BASE = 90000`). Si compartes semillas con train, contaminas la medición.
- **Nº de episodios determinista, no "los que terminen".** El `evaluate_policy` actual del script
  de train agrega "los episodios que acabaron en 50 steps" → cuenta variable. Para el protocolo,
  fija el número: corre `ceil(N / num_eval_envs)` tandas y toma exactamente N.
- **`steps_to_success`:** con `ignore_terminations=False`, el episodio termina al alcanzar éxito,
  así que la longitud de un episodio **exitoso** ≈ pasos-hasta-éxito. Definición congelada:
  *media de la longitud de episodio sobre el subconjunto de episodios con `success_once=True`*.
  (Los fallos NO entran en esta media — si no, mides "cuánto tarda en rendirse".)
- **Modo determinista del actor:** usar `predict_action` (media de la política, sin muestreo),
  que ya existe en el agente. Nada de exploración en evaluación.

**Aceptación:** llamar `evaluate(...)` dos veces con el mismo checkpoint y las mismas semillas da
**exactamente** el mismo success_rate. Si no es reproducible bit a bit, documenta la fuente de
no-determinismo del sim GPU (ManiSkill physx_cuda no siempre es 100% determinista) y mide su
magnitud corriendo la misma eval 5 veces → reporta la desviación como "ruido de piso" del protocolo.

---

### T0.2 — Parametrizar la semilla por CLI

Ahora `seed` está clavado en `PPO_MANISKILL_PARAMETERS`. Para correr 3 semillas comparables:

- Añadir `--seed` (y quizá `--total_iterations`) a `train_ppo_maniskill.py`; que sobrescriba el
  valor del config.
- Meter la semilla en el nombre del run: `..._model_seed42/` para no revolver corridas.
- Verificar que `set_seed(seed)` en `rl/common.py` cubre numpy + torch + CUDA. La semilla del sim
  se pasa por `env.reset(seed=...)` — mantener esa cadena consistente.

**Aceptación:** `--seed 42/43/44` producen tres run-dirs separados y reproducibles.

---

### T0.3 — Logging en doble eje (env-steps **y** wall-clock)

Este punto es sustantivo, no cosmético: el argumento de SwiftTD es en parte *cómputo*, y en el
Peldaño 2 vas a comparar críticos por **tiempo de pared**, no solo por muestras. La infra tiene que
soportarlo desde el día 1.

Lo que falta hoy: los `writer.add_scalar(..., iteration)` usan la iteración como eje X. Necesitas
poder graficar cualquier métrica contra:

1. **env-steps** (`global_step`, ya se calcula) — eje de eficiencia de muestras.
2. **wall-clock acumulado** — eje de eficiencia de cómputo. Falta un acumulador; añádelo:
   `cumulative_wall_time += time.time() - iter_start` y lóguealo.

**Recomendación: adoptar Weights & Biases aquí.** El plan admite "wandb o tensorboard", y TB ya
está cableado, pero W&B te da gratis las dos cosas que este peldaño necesita y TB hace mal:
- Doble eje X (env-steps vs wall-clock) sobre la misma métrica, sin re-loguear.
- Agregación entre semillas (media ± sombreado de std) — que es *literalmente* la figura del
  criterio de salida.

Costo: ~15 líneas (`wandb.init`, `wandb.log({..., "env_step": global_step, "wall_time_s": cum})`).
Manténlo detrás de un flag `--track` para no obligarte a usarlo en pruebas rápidas. Si prefieres
cero dependencias nuevas, se puede lograr en TB, pero la agregación multi-semilla la harás a mano
en el script de T0.5.

**Aceptación:** una corrida corta produce, para `eval/success_rate`, curvas legibles contra
env-steps y contra wall-clock; y dos semillas se pueden superponer con banda de incertidumbre.

---

### T0.4 — Correr el baseline privilegiado con ≥3 semillas

Con T0.1–T0.3 listos:

- Correr `--seed 42 43 44` (mínimo 3) hasta convergencia. El config apunta a 30k iteraciones
  (~10M env-steps); si el checkpoint `iter_10000` ya está cerca de plateau, valida primero cuántas
  iteraciones hacen falta de verdad para no quemar cómputo de más.
- Cada N iteraciones, la eval usa el módulo congelado de T0.1 (≥100 ep), no el de 8.
- Guardar checkpoints y curvas de las tres semillas.

**Aceptación:** tres curvas de `eval/success_rate` que convergen a un plateau consistente entre sí.
Si las semillas divergen mucho, ese es un dato del baseline y hay que reportarlo (no taparlo).

---

### T0.5 — Análisis, `PROTOCOL.md` y tabla de referencia

**`PROTOCOL.md`** (documento congelado) debe fijar por escrito:
- N de episodios de eval y `EVAL_SEED_BASE`.
- Definición exacta de cada métrica (en especial `steps_to_success`: solo sobre éxitos).
- Modo determinista del actor en eval.
- Ruido de piso del protocolo medido en T0.1.
- Versión de ManiSkill, task id, obs/control/reward mode (copiar de `PPO_MANISKILL_PARAMETERS`).

**Script de agregación** (`scripts/aggregate_baseline.py` o notebook): lee las curvas de las 3
semillas y calcula:
- `success_rate` final (media ± std entre semillas).
- **"Muestras hasta 80% de éxito"** = primer env-step donde `eval/success_rate ≥ 0.80`, por semilla;
  reportar mediana/media entre semillas. (Métrica clave del plan.)
- Retorno medio final y `steps_to_success` final.

**Tabla de referencia** (llenar — es tu *cota superior* para todo el proyecto):

| Métrica | Semilla 42 | Semilla 43 | Semilla 44 | Media ± std |
|---|---|---|---|---|
| Success rate final | | | | |
| Retorno medio final | | | | |
| Steps-to-success (éxitos) | | | | |
| Env-steps hasta 80% éxito | | | | |
| Wall-clock hasta 80% éxito | | | | |

**Aceptación (= criterio de salida del peldaño):** tabla llena, `PROTOCOL.md` escrito, y curvas
multi-semilla limpias en doble eje. A partir de aquí el protocolo está congelado.

---

## Orden sugerido y esfuerzo

Dado el presupuesto de 4–6 h/semana (agosto), y que T0.4 es tiempo de máquina, no de teclado:

1. **T0.2** (semilla CLI) — 1 sesión corta, desbloquea todo.
2. **T0.1** (módulo de eval congelado) — el trabajo real; 1–2 sesiones.
3. **T0.3** (doble eje / wandb) — 1 sesión.
4. **T0.4** (lanzar 3 semillas) — mayormente esperar; lánzalo y déjalo corriendo.
5. **T0.5** (protocolo + tabla) — 1 sesión mientras/después de que corran las semillas.

Nota: T0.4 corre en segundo plano mientras avanzas 1a del Peldaño 1 — el plan ya contempla ese
solapamiento en el calendario de agosto.

---

## Pospuesto explícitamente (no en esta guía)

- **Pipeline de simulación paralela multi-GPU en cluster** (bullet 4 del Peldaño 0 en el plan).
  El baseline se reproduce en un solo GPU por ahora. Retomar cuando el cluster esté disponible;
  no bloquea T0.1–T0.5.

---

*Un peldaño a la vez. El instrumento antes que la medición.*
