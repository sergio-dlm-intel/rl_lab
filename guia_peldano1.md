# Guía de desarrollo — Peldaño 1: Percepción realista (privilegiada → DINOv2 + depth)

> Companion operativo de `plan_swifttd_percepcion.md`.
> **Instrumento:** `PROTOCOL.md` está congelado. Este peldaño **no toca** `rl/evaluation.py`
> ni las constantes del protocolo. Si algo aquí te obliga a cambiarlas, el diseño está mal.
> **Alcance:** todo el Peldaño 1 del plan (1a pipeline + 1b entrenamiento + ablación).
> Sigue pospuesto el cluster multi-GPU; todo corre en la A6000 de `Asimov`.

---

## Qué tiene que producir este peldaño

El Peldaño 0 produjo el instrumento y la **cota superior**: `0.909 ± 0.030` de success
determinista. El Peldaño 1 produce el **número que se compara contra esa cota** — una
política que ve el cubo en vez de que se lo digan — y, tan importante como eso, **el
vector de features sobre el que el Peldaño 2 va a montar SwiftTD**.

Ese segundo producto es el que se suele olvidar y el que más restringe el diseño: el
crítico lineal de SwiftTD va a recibir *exactamente este vector*. Si aquí sale un
embedding de 31 104 dimensiones sin poolear, o uno que cambia de escala entre corridas,
el Peldaño 2 nace roto. **Diseña las features pensando en el crítico lineal, no solo en
que PPO converja.**

---

## El hallazgo que define el peldaño: el goal es invisible

Antes de escribir una línea de código, esto:

`PickCubeSO100-v1` registra `goal_site` (la esfera objetivo) en `self._hidden_objects`, y
`get_obs_sensor` llama `obj.hide_visual()` **antes** de capturar las cámaras. El objetivo
**no aparece en ninguna imagen**, y su posición se re-aleatoriza cada episodio (x, y y
altura).

Consecuencia: `goal_pos` **se queda en la observación**. No es información privilegiada de
percepción, es la *especificación de la tarea* — el equivalente a una instrucción en
lenguaje o a un waypoint dado por el operador. Quitarlo no haría el problema más honesto,
lo haría **mal planteado**: ninguna política, con ninguna arquitectura, puede adivinar una
esfera invisible que se mueve cada episodio.

Esto hay que escribirlo en `PROTOCOL.md` como enunciado de alcance, porque decide cómo se
cuenta el proyecto en el Peldaño 3: **no es "sin información privilegiada", es "sin
información privilegiada del objeto"**. Reclamar lo primero sería falso y un revisor lo
detecta en treinta segundos.

### La observación, exactamente

El estado privilegiado son 36 dimensiones. Medido, no supuesto:

| Campo | dims | Peldaño 1 |
|---|---|---|
| `agent.qpos` | 6 | **se queda** (propiocepción) |
| `agent.qvel` | 6 | **se queda** (propiocepción) |
| `extra.tcp_pose` | 7 | **se queda** (cinemática directa, no requiere ver) |
| `extra.goal_pos` | 3 | **se queda** (especificación de tarea; invisible a la cámara) |
| `extra.is_grasped` | 1 | **se queda** — concesión documentada, ver abajo |
| `extra.obj_pose` | 7 | ❌ **fuera** |
| `extra.tcp_to_obj_pos` | 3 | ❌ **fuera** |
| `extra.obj_to_goal_pos` | 3 | ❌ **fuera** |

**Se van 13 de 36 dims: exactamente las tres que requieren saber dónde está el cubo.**
Las 23 que quedan son, letra por letra, lo que ManiSkill entrega en su propio `obs_mode="rgbd"`
(`_get_obs_extra` solo agrega `obj_pose`/`tcp_to_obj_pos`/`obj_to_goal_pos` cuando
`"state" in self.obs_mode`). Es decir: **no estás inventando un setup, estás usando el
estándar de la casa**, lo cual es exactamente lo que quieres para poder comparar con la
literatura de ManiSkill.

**`is_grasped` es una concesión, no un descuido.** Es un chequeo del motor de física
(`self.agent.is_grasping(self.cube)`). El propio código de ManiSkill lo comenta: *"in
reality some people hack is_grasped into observations by checking if the gripper can close
fully or not"*. Se queda porque los baselines visuales de ManiSkill lo tienen y quitarlo
rompería la comparabilidad — pero va **registrado en `PROTOCOL.md` como concesión**, y si
sobra tiempo es la ablación más barata del proyecto (1 dimensión).

---

## Estado actual del repo (auditoría)

| Componente | Archivo | Estado | Brecha para Peldaño 1 |
|---|---|---|---|
| Protocolo de eval | `rl/evaluation.py` | ✅ congelado, 3 semillas medidas | **Ninguna — no se toca.** Recibe `obs` y se lo pasa a `agent.predict_action`; si el env entrega un tensor plano, funciona igual |
| Agente PPO | `src/ex3_ppo.py` | ✅ | Ninguna si `obs_dim` sigue siendo un entero. El actor/crítico son MLPs sobre un vector |
| Construcción de env | `make_vec_env()` en `scripts/train_ppo_maniskill.py` | ⚠️ hardcodea `obs_mode` del config | Necesita aceptar `rgbd` + `sensor_configs` + envolver con el encoder |
| Bootstrapping | loop de rollout, `infos["final_observation"]` | ⚠️ | El `final_observation` **también hay que codificarlo** (es un dict crudo) |
| Encoder visual | — | ❌ no existe | **Es el trabajo de 1a** |
| Normalizador de features | — | ❌ no existe | Crítico y fácil de olvidar; ver T1.2 |
| Teacher para distillation | `logs/.../seed44_gamma0.95/iter_2500.pt` | ✅ ya entrenado | Ninguna. Es el mejor de los tres (det 0.944) |

Traducción: **la infra de RL no necesita cambios.** Todo el peldaño vive en una capa nueva
entre el simulador y el agente.

---

## Decisión de arquitectura: el encoder es un wrapper del env, no parte del agente

Hay dos formas de meter DINO. Una mantiene el protocolo congelado y la otra no.

**❌ Encoder dentro del `PPOAgent`.** Obliga a que `evaluate()` le pase dicts al agente, a
cambiar `predict_action`, y a tocar `rl/evaluation.py`. Cada número del Peldaño 0 deja de
ser comparable. Prohibido.

**✅ Encoder como wrapper del vec-env.** El env entrega `[23 propio | features_DINO | features_depth]`
como un tensor plano, exactamente como hoy entrega 36 floats. Entonces:

- `rl/evaluation.py` queda **byte-idéntico**. El protocolo sobrevive intacto.
- `PPOAgent` queda **byte-idéntico**: solo cambia el entero `obs_dim`.
- El Peldaño 2 recibe el mismo vector que ve el actor, que es literalmente lo que pide el
  plan (`SwiftTDNonSparse` con "el mismo input que ve el actor").

Tres detalles que muerden si no se planean:

1. **`infos["final_observation"]` hay que codificarlo también.** El loop lo usa para
   bootstrappear V(s_final). Es un dict crudo. En el env de entrenamiento
   (`ignore_terminations=True`) solo ocurre en truncación, o sea una vez cada 50 pasos →
   ~2% de overhead. En el env de eval (`ignore_terminations=False`) ocurre en cada éxito.
2. **El wrapper necesita un modo "dual" desde el día 1**: capaz de emitir *además* el
   estado privilegiado de 36-d por un canal lateral (`info`). Sin eso, la distillation del
   Plan B no se puede hacer sin reescribir el wrapper — el teacher necesita la observación
   privilegiada **del mismo estado** que el student ve en píxeles. Es un flag, cuesta nada
   ahora y cuesta una reescritura después.
3. **Determinismo.** El piso de ruido 0 del protocolo se midió sobre el pipeline
   privilegiado. Autocast bf16, TF32 y cuDNN pueden romper la exactitud bit a bit. Hay que
   **re-medirlo** con el pipeline visual (T1.2), y si ya no es 0, reportar el nuevo piso.

---

## Presupuesto de cómputo (medido en esta máquina, no estimado)

Esta sección existe porque es la restricción que manda en el peldaño, y descubrirla a
mitad de camino cuesta semanas.

**Medido**, 1024 envs, una iteración = 50 pasos = 51 200 env-steps:

| Componente | s / iteración | Nota |
|---|---|---|
| Sim solo (`obs_mode="state"`) | 1.05 | 48 647 steps/s |
| Sim + render RGB-D 128² | 3.36 | 15 229 steps/s — **el render solo cuesta 3.2×**. A 126² es marginalmente más barato; medido a 128², úsalo como cota superior |
| Update de PPO (baseline) | ~1.85 | por diferencia: 2.9 total − 1.05 sim |
| DINOv2 **ViT-S/14**, 126², fp32 | 8.68 | 5 891 img/s |
| DINOv2 **ViT-S/14**, 126², bf16 autocast | **4.84** | 10 594 img/s |
| DINOv2 ViT-S/14, 224², bf16 | 15.65 | 3 271 img/s |
| DINOv2 ViT-B/14, 126², bf16 | 12.33 | 4 152 img/s |
| DINOv2 ViT-B/14, 224², bf16 | 40.94 | 1 251 img/s |

**Intento directo (ViT-S, 126², bf16, encoder en cada paso):**
`3.36 render + 4.84 DINO + ~1.85 update ≈ 10.1 s/iter` — contra **2.9 s/iter** del baseline
privilegiado. **3.5× más lento por muestra.**

| Configuración | h / semilla | 3 semillas |
|---|---|---|
| Baseline privilegiado (2500 it) | 2.07 | 6.2 h ✅ ya hecho |
| Visual, 2500 it | 7.0 | 21 h |
| Visual, 1500 it | **4.2** | **12.6 h** |
| Visual ViT-B, 2500 it | 12.2 | 37 h |
| Visual 224², 2500 it | 14.5 | 43 h |

Y la ablación son **tres brazos** (solo DINO / solo depth / ambos). A 3 semillas × 3 brazos
× 7 h = **63 h de GPU continua** para el intento directo. Eso no cabe en septiembre.

**Cuatro recortes, en orden de preferencia:**

1. **Bajar el presupuesto a 1500 iteraciones (76.8M env-steps).** No es un recorte
   arbitrario: el baseline ya está en plateau hacia la iteración 1500–1600 (det 0.906 en
   1500 contra 0.909 de plateau final), y cruzó el 80% a 56.3M ± 8.9M env-steps. 1500
   iteraciones dejan margen sobre esa cifra. **Ahorra 40% y no cambia ninguna conclusión.**
2. **bf16 autocast en el encoder.** 1.8× sobre DINO, gratis, y el encoder está congelado —
   no hay gradientes que se degraden. Verificar que no rompe el determinismo (ver T1.2).
3. **Screening de la ablación a 1 semilla, y 3 semillas solo al ganador.** Las ablaciones
   responden "¿qué modalidad aporta?", no "¿cuál es el número final?". Para lo primero, una
   semilla y una diferencia grande bastan; para lo segundo tienes el Peldaño 0 diciéndote
   que hacen falta 3.
4. **Frame-skip en la percepción (k=2).** Parte a la mitad el costo de DINO, pero **cambia
   el POMDP** (features rancias de un paso). No es un default: es un brazo del experimento,
   y si lo usas se reporta.

Con (1)+(2)+(3): screening 3 brazos × 1 semilla × 4.2 h ≈ **13 h**, final 3 semillas × 4.2 h
≈ **13 h**. Total ~26 h ≈ tres o cuatro corridas nocturnas. Eso sí cabe.

**Regla de oro del wall-clock (heredada del Peldaño 0):** una corrida a la vez, GPU
exclusiva. El eje de tiempo de pared es primario para el Peldaño 2 y la contención lo
destruye.

---

## Criterio de salida (del plan, operacionalizado)

> Política visual con ≥70–80% del success rate del baseline privilegiado.

Con el baseline ya medido en `0.909 ± 0.030` (determinista, protocolo congelado):

- **Meta: success determinista entre 0.64 y 0.73.**
- **Umbral de detección: 0.06.** Dos brazos que difieren menos que ~2× la desviación entre
  semillas no difieren. Esto aplica a la ablación: si "solo DINO" da 0.68 y "ambos" da 0.71,
  **son iguales** y así hay que reportarlo.
- Se reporta en **ambos modos** (determinista titular, estocástico entre paréntesis), y se
  reporta también el gap contra el baseline, porque *ese gap es parte de la historia*.

Entregables:

- **E1.** Contrato de observación congelado y escrito en `PROTOCOL.md` (qué sale, qué se
  queda, y por qué `goal_pos` se queda).
- **E2.** `rl/perception.py`: encoder congelado + normalizador congelado, con perfil de
  latencia medido y punto de operación elegido y justificado.
- **E3.** Política visual entrenada con ≥3 semillas, evaluada con `rl.evaluation.evaluate`
  sin modificar.
- **E4.** Tabla del Peldaño 1 en `PROTOCOL.md` + ablación de modalidades + el gap documentado.

---

## Tareas

### T1.1 — Congelar el contrato de observación *(antes de escribir código)*

Escribir en `PROTOCOL.md` una sección "Peldaño 1 — observación" con la tabla de 36 dims de
arriba, la razón de `goal_pos` (goal invisible, con la referencia a `_hidden_objects`), y la
concesión de `is_grasped`.

**Aceptación:** alguien que lea solo `PROTOCOL.md` puede reconstruir el vector de
observación exacto sin abrir el código.

---

### T1.2 — `rl/perception.py`: el encoder congelado *(el trabajo real de 1a)*

Un wrapper sobre `ManiSkillVectorEnv` que convierte el dict RGB-D en un tensor plano.

**Resolución: renderizar directo a 126×126.** Verificado que funciona:
`gym.make(..., sensor_configs=dict(width=126, height=126))`. 126 = 9×14 → **9×9 = 81 patch
tokens**, sin resize ni crop (128 no es múltiplo de 14; interpolar para llegar a 126 sería
introducir un artefacto gratis).

**Agregación — la decisión que hereda el Peldaño 2.** 81 tokens × 384 dims = 31 104 crudo,
inviable. El plan pide "patch tokens + pooling espacial ligero, NO solo el CLS":

| Opción | dims | Veredicto |
|---|---|---|
| Solo CLS | 384 | ❌ el plan lo descarta: aplasta la información espacial que pick-and-place necesita |
| Mean-pool 3×3 regiones (3×3 patches c/u) | 9 × 384 = **3 456** | ✅ **empezar aquí** |
| Mean-pool 9×9 (sin poolear) | 31 104 | ❌ buffer de 6.4 GB por rollout |

Con 3×3: el buffer de rollout guarda `51 200 × 3 560 × 4 B ≈ 0.73 GB`. Cabe de sobra en los
48 GB, pero medirlo antes de lanzar 4 horas de corrida.

**Depth:** downsample a 9×9 por average-pool (81 dims), alineado uno-a-uno con la grilla de
patches de DINO. Convertir a metros primero — llega como `int16` en milímetros (rango
medido: 213–2592 mm). La alineación con la grilla no es cosmética: hace que la ablación
"solo depth vs solo DINO vs ambos" compare dos vistas del *mismo* layout espacial.

**Dimensión total: 23 + 3 456 + 81 = 3 560.**

**Normalizador congelado — el punto que más fácil se pasa por alto.** Las features de DINO
no viven en el mismo rango que un `qpos`. Estimar media/std por dimensión sobre ~50k frames
(mitad política aleatoria, mitad rollouts del teacher privilegiado), **guardarlas a disco y
congelarlas**. No usar un normalizador corriente que se actualice durante el entrenamiento:
en el Peldaño 2 vas a comparar dos críticos sobre "las mismas features", y un normalizador
que deriva hace que "las mismas" sea mentira.

**Aceptación:**
1. `evaluate(agent, wrapped_eval_env)` corre **sin tocar `rl/evaluation.py`** y devuelve
   métricas coherentes (una política random da ~0.00 de success — si da más, el wrapper o
   el env están mal).
2. **Piso de ruido re-medido:** correr `evaluate` 5 veces sobre el mismo checkpoint con el
   pipeline visual. Si ya no es bit-exacto (autocast/TF32/cuDNN), reportar la desviación
   como nuevo piso en `PROTOCOL.md`. Un piso >1 episodio invalida comparaciones finas.
3. Perfil de latencia medido y punto de operación escrito (modelo, resolución, precisión,
   frame-skip) con la proyección de h/semilla.

---

### T1.3 — Cablear el entrenamiento

- `make_vec_env` acepta `obs_mode` y `sensor_configs`, y envuelve con el encoder.
- Codificar `infos["final_observation"]` antes de pasarlo a `agent.critic(...)`.
- `--encoder {none,dino,depth,dino+depth}` por CLI, porque la ablación son cuatro brazos con
  el mismo script y no cuatro scripts.
- Loguear, además de lo de siempre: `time/encoder_s` por iteración. El Peldaño 2 compara por
  tiempo de pared; necesitas saber qué fracción es percepción y qué fracción es el crítico.

**Aceptación:** una corrida corta (50 it) con `--encoder dino+depth` produce curvas en ambos
ejes y un `s/iter` dentro de ±20% de lo proyectado en T1.2.

---

### T1.4 — Intento directo, con disparador de Plan B **pre-comprometido**

PPO tal cual, observación visual, seed 42, 1500 iteraciones.

El plan ya avisa: *"Expectativa realista: convergencia más lenta o fallo. No es derrota, es
dato."* El problema no es que falle, es no haber decidido **de antemano** cuándo dejar de
insistir. Así que se decide ahora:

> **Disparador:** si en la iteración 1500 el success determinista está por debajo de **0.30**,
> se para y se pasa al Plan B. (El baseline privilegiado iba en 0.906 a esa altura.)
>
> **Zona intermedia (0.30–0.64):** el intento directo *aprende* pero no llega. Vale una sola
> extensión a 2500 iteraciones antes de decidir; si el plateau sigue bajo 0.64, Plan B.

Escribirlo antes de lanzar. Un umbral decidido mirando la curva no es un umbral.

**Aceptación:** curva de `eval/success_rate` en ambos ejes, y una decisión tomada por la
regla de arriba, registrada con fecha.

---

### T1.5 — Plan B: teacher-student *(probablemente necesario)*

1. **Teacher:** `logs/ppo_maniskill/26_09_12_14_33_59_model_seed44_gamma0.95/iter_2500.pt`
   — el mejor de las tres semillas (det 0.944). Ya está pagado.
2. **Student:** misma arquitectura, observación visual. BC sobre las acciones del teacher.
   Requiere el modo dual del wrapper (T1.2): el teacher lee las 36-d privilegiadas y el
   student los 3 560-d visuales **del mismo paso**.
3. **DAgger sobre BC simple** si BC se queda corto: el student visita estados que el teacher
   nunca visitó, y ahí es donde se rompe. DAgger existe exactamente por eso.
4. **Fine-tuning con PPO** desde los pesos del student.

**Aceptación:** el student alcanza ≥0.64 det *o* queda documentado dónde se atoró — con
métrica separada de "error de clonación" (MSE contra la acción del teacher) frente a
"success", porque un student puede clonar bien y aun así fallar la tarea, y eso es un
hallazgo distinto de clonar mal.

---

### T1.6 — Ablación de modalidades

Tres brazos: **(a) solo DINO**, **(b) solo depth**, **(c) ambos**. Screening a 1 semilla;
3 semillas solo al ganador (y al segundo, si están dentro de 0.06 entre sí).

Vale la pena anticipar el resultado plausible para no auto-engañarse después: **depth solo
podría ir sorprendentemente bien** en esta tarea — un cubo sobre una mesa plana es casi
trivial de segmentar por profundidad, y `goal_pos` ya viene dado. Si eso pasa, es un
resultado honesto y hay que reportarlo así, no enterrarlo porque "DINO era el punto". De
hecho fortalece el Peldaño 2: un vector de features más chico y más limpio es mejor terreno
para un crítico lineal.

**Aceptación:** tabla de tres brazos, con la regla de 0.06 aplicada explícitamente al decir
cuáles empatan.

---

### T1.7 — Tabla del Peldaño 1 en `PROTOCOL.md`

Mismo formato que la tabla del baseline. Determinista titular, estocástico entre paréntesis.

| Métrica | Semilla 42 | Semilla 43 | Semilla 44 | Media ± std | vs baseline |
|---|---|---|---|---|---|
| Success rate final | | | | | |
| Steps-to-success | | | | | |
| Env-steps hasta 80% | | | | | |
| Wall-clock hasta 80% | | | | | |
| s/iteración (percepción) | | | | | |

Más: la tabla de ablación, el piso de ruido re-medido, el punto de operación del encoder, y
**el gap contra el privilegiado con su interpretación**. El gap no es una nota al pie: es el
resultado del peldaño.

---

## Orden sugerido y esfuerzo

Presupuesto real: 4–6 h/semana de *atención*. El tiempo de máquina es gratis si se lanza de
noche.

1. **T1.1** contrato de observación — 1 sesión corta. Desbloquea y evita rediseños.
2. **T1.2** `rl/perception.py` + normalizador + piso de ruido — **2–3 sesiones, el trabajo real**.
3. **T1.3** cableado + CLI de ablación — 1 sesión.
4. **T1.4** intento directo — lanzar y esperar (4.2 h de máquina).
5. **T1.5** Plan B si se dispara — 2–4 sesiones. Es el tramo con más varianza del peldaño.
6. **T1.6** ablación — mayormente máquina (~13 h), lanzada por tandas nocturnas.
7. **T1.7** tabla y escritura — 1 sesión.

---

## Riesgos propios de este peldaño

| Riesgo | Probabilidad | Mitigación |
|---|---|---|
| El intento directo no converge | **Alta** — el plan ya lo asume | Plan B pre-comprometido en T1.4. No es derrota, es el camino esperado |
| El presupuesto de cómputo se dispara con la ablación | **Alta** | Ya acotado arriba: 1500 it + bf16 + screening a 1 semilla. Revisar la proyección *antes* de cada tanda |
| El piso de ruido del protocolo deja de ser 0 | Media | Se mide en T1.2. Si sube, se reporta y se ajusta el umbral de detección hacia arriba |
| Una sola cámara base no ve bien el agarre | Media | Existe la opción de una cámara de muñeca, **pero es scope creep**: solo si la ablación muestra que el cuello de botella es percepción del agarre, y documentándolo como cambio de setup |
| Normalizador que deriva entre etapas | Media | Congelarlo a disco en T1.2. Es barato ahora e imposible de arreglar retroactivamente |
| Reclamar "sin información privilegiada" | Media | El enunciado correcto es **"sin información privilegiada del objeto"**. `goal_pos` e `is_grasped` quedan, y están documentados |

---

## Pospuesto explícitamente (no en esta guía)

- **Cluster multi-GPU.** Sigue pospuesto; todo corre en la A6000 de `Asimov`.
- **Cámara de muñeca / segunda vista.** Solo si la ablación lo justifica.
- **Fine-tuning del encoder.** DINOv2 va **congelado**: es la premisa de la pregunta de
  investigación, no un hiperparámetro.
- **Cualquier cosa del Peldaño 4.** Cero excepciones, como dice el plan.

---

*Un peldaño a la vez. El gap también es resultado.*
