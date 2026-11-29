# Plan de preparación (PyDay SDQ 2026, charla el sábado 5 dic 2026)

Meta: todo listo el jueves 3 dic. Marcar cada día con [x] al terminar.
Contexto completo de la charla en `CLAUDE.md`.

## Calendario

- [ ] **Sáb 28 nov** — Base de código.
  - `model.py`: agregar `self.hook_pattern = nn.Identity()` en `Head.__init__` y `scores = self.hook_pattern(scores)` justo después del softmax y antes del dropout.
  - `main.py`: guardar `torch.save(model.state_dict(), "model.pt")` tras entrenar.
  - Iniciar el entrenamiento en segundo plano. Si tomaría más de ~1-1.5 h en el M2 Pro, usar Colab con GPU.
  - Dos commits pequeños (hook / guardado).
  - Estudiar ARENA 1.2 secciones 1-2 mientras entrena.
- [ ] **Dom 29 nov** — Análisis 1 (patrones de atención) y 2 (puntaje de inducción) en `interp.py`.
  - **Punto de control de riesgo:** si no hay cabezas de inducción al final del día, activar el Plan B el lunes.
- [ ] **Lun 30 nov** — Análisis 3 (ablación con control) y 4 (logit lens).
- [ ] **Mar 1 dic** — Notebook de demo que corra de principio a fin. Precalcular lo pesado, exportar figuras a `figures/`. Esqueleto de diapositivas.
- [ ] **Mié 2 dic** — Terminar diapositivas y notas por sección, incluida la diapositiva de cierre "lo que no demostré hoy" (QK/OV).
- [ ] **Jue 3 dic** — Ensayo completo con cronómetro y demo sin conexión. Recortar lo que no quepa. **Todo listo.**
- [ ] **Vie 4 dic** — Colchón y ensayo ligero. PDF de las diapositivas, copia de las figuras, cargador y adaptadores.
- [ ] **Sáb 5 dic** — Charla.

## Reglas

- Fuera de alcance salvo que sobre tiempo el martes: QK/OV, atribución directa, SAEs, steering.
- Commits pequeños, uno por cambio, para poder reordenarlos con cherry-pick.
- Antes de pasar a la siguiente técnica, poder explicar el porqué de cada línea.
