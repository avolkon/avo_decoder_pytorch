# Статический разбор стартового ноутбука

**Файл:** `notebooks/starter_template.ipynb` — точная копия стартового шаблона из задания.
**Источник:** [шаблон в Colab](https://colab.research.google.com/drive/1h23aw0AYG_fPK-S9re1wF9V5Dx-jZW5U?usp=sharing), скачан 2026-12-20 (Europe/Moscow) по ссылке `https://drive.google.com/uc?export=download&id=1h23aw0AYG_fPK-S9re1wF9V5Dx-jZW5U`.
**Размер и контрольная сумма:** 41 696 байт, sha256 `bc301a37b01ae2fa3e0ddc88daa535c08530963640224df0792eef3017f0a408`.
**Формат:** валидный JSON, nbformat 4.5; 44 ячейки (28 кодовых, 16 markdown); сохранённых выводов нет (`outputs = []`, `execution_count = null` у всех кодовых ячеек).
**Способ разбора:** только статическое чтение JSON и исходников ячеек. Код ноутбука **не выполнялся**. Числа по корпусу ниже получены отдельной загрузкой файла `onegin.txt` и подсчётом символов, без запуска ячеек ноутбука и без обучения BPE.

## 1. Сводная таблица ячеек

Статус: **готовая** — ячейка шаблона, которую ТЗ запрещает менять («готовые ячейки (данные, оценка, обвязка экспериментов) не меняются»); **TODO** — заготовка, которую заполняет студентка; **ответ** — markdown с заглушкой «…» для ответа своими словами.

| № | Тип | Раздел / содержание | Статус |
|---|---|---|---|
| 0 | md | Титул «ДЗ 1. Собственная decoder-модель на PyTorch», постановка, вход `(B, T)`, выход `(B, T, V)` | готовая |
| 1 | md | Инструкция: копия на свой Drive, GPU, `QUICK_RUN = True` сначала, затем `False` и перезапуск | готовая |
| 2 | code | Импорты, `SEED = 42`, `DEVICE`, `torch.manual_seed(SEED)` | готовая |
| 3 | md | «## 1. Данные и цели (1 балл)» | готовая |
| 4 | code | Скачивание `onegin.txt` по `DATA_URL` | готовая |
| 5 | code | Удаление табуляций, разбиение 0.9 по символам | готовая |
| 6 | code | Печать числа символов train / validation | готовая |
| 7 | code | Byte-level BPE: `PAT`, `get_stats`, `merge`, `train_bpe`, `encode`, `decode` | готовая |
| 8 | code | `train_bpe(train_text, 512)`, кодирование train и val | готовая |
| 9 | code | Печать размера словаря и числа токенов | готовая |
| 10 | code | `get_batch` со сдвигом цели на один токен, игрушечный пример | готовая |
| 11 | md | **Вопрос 1** (разбиение до BPE; сдвиг целей и causal mask), «Ответ: …» | ответ |
| 12 | md | «### Параметры всех четырёх прогонов», разрешение уменьшить бюджет одинаково | готовая |
| 13 | code | `QUICK_RUN`, `BASE_CONFIG`, гиперпараметры обучения, `ARTIFACTS` | готовая; переключение `QUICK_RUN` предусмотрено самим шаблоном |
| 14 | code | Печать режима и числа шагов | готовая |
| 15 | md | «## 2. Causal attention и decoder (7 баллов)», «### 2.1. Внимание (4 балла)», схема Pre-LN | готовая |
| 16 | code | `sinusoidal_positions(length, width)` | готовая |
| 17 | code | `class CausalSelfAttention` — **TODO 1** | TODO |
| 18 | md | «### 2.2. Сборка модели (3 балла)» | готовая |
| 19 | code | `class DecoderBlock` — **TODO 2** | TODO |
| 20 | code | `class DecoderLM` — **TODO 3** | TODO |
| 21 | code | `check_baseline()` — самопроверка части 2 | готовая |
| 22 | md | **Вопрос 2** (формы Q/K/V и маски; маска до softmax; `eval()` и `no_grad()`), «Ответ: …» | ответ |
| 23 | md | «## 3. Обучение (3 балла)» | готовая |
| 24 | code | `train_step` — **TODO 4** | TODO |
| 25 | code | `evaluate` (готовая) и `check_training()` | готовая |
| 26 | md | «## 4. RMSNorm, SwiGLU, RoPE (4 балла)», формулы 4.1–4.3 | готовая |
| 27 | code | `class RMSNorm` — **TODO 5** | TODO |
| 28 | code | `class SwiGLU` — **TODO 6** | TODO |
| 29 | code | `apply_rope` — **TODO 7** | TODO |
| 30 | code | `check_modern_components()` — самопроверка части 4 | готовая |
| 31 | md | **Вопрос 3** (ожидания по параметрам и val loss до обучения), «Ответ: …» | ответ |
| 32 | md | «## 5. Генерация, эксперименты и передача модели (5 баллов)», «### 5.1. Генерация и сохранение (2 балла)» | готовая |
| 33 | code | `generate` — **TODO 8** | TODO |
| 34 | code | `save_checkpoint`, `load_checkpoint` (готовые) и `check_generation_and_checkpoint()` | готовая |
| 35 | md | «### 5.2. Четыре последовательных эксперимента», таблица конфигураций | готовая |
| 36 | md | Что считается на каждом checkpoint | готовая |
| 37 | code | `sync_device`, `run_experiment` | готовая |
| 38 | code | Список `experiments`, цикл прогонов, запись `results.csv` | готовая |
| 39 | code | Печать таблицы и графики кривых, `loss_curves.png` | готовая |
| 40 | code | Генерация по двум промптам, `temperature` 0.0 и 0.8 | готовая |
| 41 | code | Запись `samples.json` | готовая |
| 42 | md | «### 5.3. Итоговый анализ — TODO 9», вопросы 1–6 | готовая (вопросы) |
| 43 | md | «**Ваш анализ:** …» | ответ |

Итого TODO с кодом — 8 (TODO 1–8), плюс «TODO 9» — итоговый анализ, плюс три ответа на вопросы 1–3.

## 2. Готовые ячейки: сигнатуры и поведение

### Импорты и seed (ячейка 2)
```python
import csv, json, math, re, shutil, time, urllib.request
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED)
```
Внешние пакеты: `torch`, `matplotlib`. `shutil` импортирован, но в ячейках не используется. Версии пакетов в ноутбуке не зафиксированы.

### Данные (ячейки 4–6)
- `DATA_URL = 'https://raw.githubusercontent.com/neychev/small_DL_repo/master/datasets/onegin.txt'`; файл сохраняется как `onegin.txt` в рабочей папке, если его ещё нет.
- `TEXT = data_path.read_text(encoding='utf-8').replace('\t', '')`; `split = int(0.9 * len(TEXT))`; `train_text, val_text = TEXT[:split], TEXT[split:]` — разбиение по символам, до токенизации.
- Проверка файла 2026-12-20: HTTP 200, 262 521 байт, sha256 `2990bb79495c017175794596e9b5f98e9e10cf569197e4c561bdd9a2853fb948`; 152 374 символа, из них 10 486 табуляций; после удаления табуляций 141 888 символов; граница `split = 127 699`, то есть train 127 699 и validation 14 189 символов.

### BPE (ячейки 7–9)
- `PAT = re.compile(r" ?\w+| ?[^\w\s]+|\s+")` — предварительное разбиение на куски.
- `get_stats(words)` — частоты пар соседних токенов; `merge(ids, pair, new_id)` — замена пары новым id.
- `train_bpe(text, vocab_size)` — старт с 256 байтовых токенов, слияния до `vocab_size`; возвращает `(merges, vocab)`.
- `encode(text, merges)` — на каждом шаге сливает пару с наименьшим рангом в `merges`; `decode(ids, vocab)` — склейка байтов, `errors="replace"`.
- `merges, vocab = train_bpe(train_text, 512)`; `V = len(vocab)`; `train_ids`, `val_ids` — `torch.tensor` из закодированных текстов. BPE обучается только на `train_text`.

### Батчи (ячейка 10)
```python
def get_batch(ids, batch_size, context, generator):
```
Случайные старты `torch.randint(len(ids) - context, (batch_size,), generator=generator)`; `x = ids[s:s+context]`, `y = ids[s+1:s+context+1]` — цель сдвинута на один токен. Возвращает `(x, y)` на `DEVICE`.

### Конфигурация (ячейка 13)
```python
QUICK_RUN = False
BASE_CONFIG = dict(
    vocab_size=V, d_model=192, n_layers=4, n_heads=6, max_seq_len=128,
    dropout=0.1, norm_type='layernorm', ffn_type='relu', pos_type='sinusoidal',
)
BATCH_SIZE = 32
TRAIN_STEPS = 1000
EVAL_EVERY = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
if QUICK_RUN:
    BASE_CONFIG.update(d_model=48, n_layers=2, n_heads=3, max_seq_len=32)
    BATCH_SIZE, TRAIN_STEPS, EVAL_EVERY = 4, 20, 10
ARTIFACTS = Path('artifacts_quick' if QUICK_RUN else 'artifacts')
```
В скачанном шаблоне `QUICK_RUN = False`, хотя ячейка 1 советует сначала включить `True`.

### Позиции (ячейка 16)
`sinusoidal_positions(length, width)` — таблица `(length, width)`: sin на чётных столбцах, cos на нечётных, частоты `exp(arange(0, width, 2) * (-log(10000)/width))`.

### Оценка (ячейка 25)
```python
@torch.no_grad()
def evaluate(model, ids, batch_size=32):
```
Средний NLL на целевой токен: `x, y = ids[:-1], ids[1:]`; непересекающиеся окна `max_seq_len` плюс неполный хвост; `model.eval()`, затем восстановление прежнего режима.

### Эксперименты (ячейки 37–41)
- `sync_device()` — `torch.cuda.synchronize()` при CUDA.
- `run_experiment(name, config)`: `torch.manual_seed(SEED)`; новая `DecoderLM(config)`; `AdamW(lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)`; генератор батчей `torch.Generator().manual_seed(SEED)` создаётся заново в каждом прогоне, поэтому порядок батчей одинаков. На шаге 0 и каждые `EVAL_EVERY` шагов считаются train loss на `train_ids[:8193]` и val loss на всём `val_ids`; лучший по validation checkpoint сохраняется в `ARTIFACTS / f'{name}.pt'`; история пишется в `{name}_history.json`. Возвращает `summary` с полями `name, parameters, best_step, train_loss, val_loss, ppl, train_seconds` и `history`. Время `train_seconds` не включает время оценки.
- `experiments`:
  | Имя | `norm_type` | `ffn_type` | `pos_type` |
  |---|---|---|---|
  | baseline | layernorm | relu | sinusoidal |
  | rmsnorm | rmsnorm | relu | sinusoidal |
  | swiglu | rmsnorm | swiglu | sinusoidal |
  | rope | rmsnorm | swiglu | rope |
- Сводка пишется в `ARTIFACTS / 'results.csv'`; таблица печатается; два графика (train на фиксированном срезе и validation) сохраняются в `loss_curves.png`.
- `PROMPTS = ['Мой дядя самых честных правил,\n', 'Любви все возрасты покорны;\n']`; для каждой модели загружается лучший checkpoint, для каждого промпта и `temperature` из `(0.0, 0.8)` вызывается `generate(model, prefix, max_new_tokens=80, temperature=...)` после `torch.manual_seed(SEED)`. Итого 4 × 2 × 2 = 16 продолжений. `samples.json` сохраняет список.

### Checkpoint (ячейка 34)
```python
def save_checkpoint(path, model, merges, step, val_loss):
def load_checkpoint(path):
```
Сохраняются `model_state`, `config`, `step`, `val_loss`, `merges`; загрузка `torch.load(..., map_location=DEVICE, weights_only=True)`, восстановление словаря, `DecoderLM(checkpoint['config'])`.

## 3. TODO-ячейки: точные сигнатуры

| TODO | Ячейка | Сигнатура / заготовка | Что заполнить (по md шаблона и критериям) |
|---|---|---|---|
| 1 | 17 | `class CausalSelfAttention(nn.Module)`: `__init__(self, config)`, `forward(self, x)`, «x: (B, T, C), результат: (B, T, C)» | В `__init__` заданы `n_heads`, `head_dim = d_model // n_heads`, `pos_type`; проекции `q_proj, k_proj, v_proj, out_proj, attn_dropout` стоят как `= ...`. В `forward`: Q/K/V, головы `(B, H, T, D)`, RoPE для Q и K при `pos_type == 'rope'`, `Q @ K.transpose(-2, -1) / sqrt(D)`, маска запрещает только `j > i`, softmax по ключам, dropout весов, умножение на V, объединение голов (transpose, затем reshape), выходная проекция |
| 2 | 19 | `class DecoderBlock(nn.Module)`: `__init__(self, config)`, `forward(self, x)` | Конструктор готовый: `norm1, norm2` = `nn.LayerNorm` или `RMSNorm`; `attention`; `ffn` = две `nn.Linear(..., bias=False)` с `ReLU` и шириной `4 * width` или `SwiGLU(width)`; `dropout`. Forward: Pre-LN, `u = x + Dropout(Attention(Norm1(x)))`, `z = u + Dropout(FFN(Norm2(u)))` |
| 3 | 20 | `class DecoderLM(nn.Module)`: `__init__(self, config)`, `forward(self, input_ids)`, «input_ids: LongTensor (B, T), T <= max_seq_len; возвращает логиты (B, T, V)» | Конструктор готовый: `embedding`, буфер `positions`, `dropout`, `blocks`, `final_norm`, `lm_head = nn.Linear(width, vocab_size, bias=False)`; есть `assert input_ids.shape[1] <= max_seq_len`. Forward: эмбеддинги (+ dropout), позиции только при `pos_type == 'sinusoidal'`, блоки, финальная нормализация, `lm_head`, без softmax |
| 4 | 24 | `def train_step(model, optimizer, x, y)`, «Один шаг обновления весов; вернуть loss как float.» | `model.train()`, `zero_grad`, логиты, cross-entropy по `(B·T, V)`, проверка конечности loss, `backward`, clipping нормы до 1.0 с `error_if_nonfinite=True`, `optimizer.step()`, возврат числа |
| 5 | 27 | `class RMSNorm(nn.Module)`: `__init__(self, width, eps=1e-6)`, `forward(self, x)` | `self.weight = nn.Parameter(torch.ones(width))`, `self.eps`; нормировка последней оси на корень из среднего квадрата с eps, умножение на `weight`; без вычитания среднего и без beta |
| 6 | 28 | `class SwiGLU(nn.Module)`: `__init__(self, width)`, `forward(self, x)` | `hidden = 8 * width // 3`; `self.gate, self.up, self.down` стоят как `= ...`; forward: `down(SiLU(gate(x)) ⊙ up(x))`; линейные слои без смещения (смещения отключены по md части 2) |
| 7 | 29 | `def apply_rope(x, offset=0)`, «Поворот соседних пар: (B, H, T, D) → (B, H, T, D); позиция токена t равна offset + t.» | Частоты `10000^(−2i/D)`, позиции `offset + t`, поворот соседних пар `(2i, 2i+1)`; частоты и позиции на устройстве входа |
| 8 | 33 | `@torch.no_grad()` `def generate(model, input_ids, max_new_tokens=80, temperature=1.0)`, «Дописывает max_new_tokens токенов к префиксу (B, T); temperature=0 — greedy.» | Внутри уже есть `model.eval()`. Сохранять весь префикс, подавать последние `max_seq_len` токенов, брать логиты последней позиции; `temperature=0` — argmax, иначе softmax с температурой и `torch.multinomial`; дописывать один токен |
| 9 | 42–43 | markdown «### 5.3. Итоговый анализ — TODO 9», «**Ваш анализ:** …» | Ответы на 6 вопросов итогового анализа |

Ответы на вопросы по ходу: ячейка 11 (вопрос 1), ячейка 22 (вопрос 2), ячейка 31 (вопрос 3).

## 4. Встроенные самопроверки

| Проверка | Ячейка | Что проверяет | Условия |
|---|---|---|---|
| `check_baseline()` | 21 | Внимание совпадает с `F.scaled_dot_product_attention(q, k, v, is_causal=True)` после `out_proj` (`atol=2e-5`); форма логитов `(2, 12, V)` и конечность; причинность: изменение токенов с позиции 6 не меняет логиты первых 6 позиций; логиты первых 6 позиций совпадают с прогоном укороченного входа | `dropout=0.0`, seed 123. **Единственное разрешённое место для SDPA** |
| `check_training()` | 25 | 80 шагов `train_step` на одном батче: `losses[-1] < 0.25 * losses[0]`; все градиенты конечны | `vocab_size=32`, 1 слой, `lr=0.01`, seed 13 |
| `check_modern_components()` | 30 | RMSNorm совпадает с формулой и конечна на нулях; SwiGLU совпадает с `down(silu(gate(x)) * up(x))`; число параметров SwiGLU `== 2 * 48 * (4 * 48)`; RoPE сохраняет норму; при позиции 0 без offset поворот тождественный; сдвиг offset на 5 у обеих последовательностей не меняет скалярное произведение; точный поворот `quad` при `offset=1`; RoPE подключена: перестановка первых двух токенов меняет логиты последней позиции у однослойной модели; обнуление `model.positions` не меняет логиты (синусоиды при RoPE не добавляются); градиенты конечны | seed 7, конфигурация rmsnorm + swiglu + rope |
| `check_generation_and_checkpoint()` | 34 | Форма greedy ` (1, len(prefix) + 12)`, префикс сохранён, повтор greedy даёт тот же результат; sampling с `temperature=0.8` даёт индексы `< V`; roundtrip checkpoint: конфигурация, merges, vocab совпадают; логиты восстановленной модели совпадают; greedy после загрузки совпадает | `max_seq_len=8`, промпт «Мой дядя», генерация 12 токенов длиннее окна — проверяется обрезка контекста |

Все проверки вызываются сразу в своих ячейках, поэтому «Выполнить все» падает на первой нереализованной TODO.

## 5. Ограничения и запреты из шаблона и ТЗ
- Нельзя менять готовые ячейки (данные, оценка, обвязка экспериментов) — ТЗ.
- Запрещены `nn.MultiheadAttention`, `nn.Transformer*`, `nn.RMSNorm`, готовые языковые модели и `Trainer`; `F.scaled_dot_product_attention` — только в готовой самопроверке — ТЗ.
- Pre-LN с финальной нормализацией во всех вариантах; смещения линейных слоёв отключены; входные и выходные эмбеддинги раздельные — md ячейки 15.
- Каждая из четырёх моделей обучается с нуля — md ячейки 35.
- Уменьшение модели или бюджета допустимо только одинаково для всех четырёх конфигураций с указанием причины — ТЗ и md ячейки 12.

## 6. Наблюдения и ловушки
1. **Конструкторы тоже нужно заполнить.** В `CausalSelfAttention.__init__` пять атрибутов и в `SwiGLU.__init__` три стоят как `= ...`. Если заполнить только `forward`, создание объекта упадёт. ТЗ прямо называет «проекции в конструкторе» и «SwiGLU (матрицы и forward)».
2. **`QUICK_RUN = False` в шаблоне.** Инструкция шаблона и ТЗ требуют сначала `QUICK_RUN = True`, затем перезапуск с `False`.
3. **Порядок ячеек и зависимости.** `DecoderBlock.__init__` ссылается на `RMSNorm` и `SwiGLU`, которые определены ниже (ячейки 27–28). Определение класса не вызывает конструктор, поэтому «Выполнить все» сверху вниз работает, но повторный запуск ячейки 21 после правок требует, чтобы ячейки 27–29 уже были выполнены.
4. **Нумерация TODO.** В коде TODO 1–8, в md итогового анализа — «TODO 9», которого нет в списке «восемь TODO» ТЗ.
5. **Вопрос 2** в шаблоне начинается с опечатки «окажите формы…»; смысл ясен из критерия 2.
6. **Dropout.** В режиме `eval()` dropout отключён; самопроверки внимания идут при `dropout=0.0`, поэтому пропуск dropout весов внимания проверка может не поймать, а критерий 2 снижает за это балл до 3.
7. **Маска.** Диагональ разрешена; полностью замаскированная строка дала бы NaN (критерий 2, 1 балл).
8. **RoPE и позиции окон.** В генерации позиции каждого переданного окна начинаются с нуля (md ячейки 32), обучение и генерация вызывают `apply_rope` с `offset=0`; offset нужен только тестам.
9. **Генерация длиннее окна.** Проверка генерирует 12 токенов при `max_seq_len=8`, поэтому без обрезки контекста сработает `assert` в `DecoderLM.forward`.
10. **Выбор checkpoint.** Лучший checkpoint выбирается по validation, поэтому validation не является независимым тестом (вопрос 3 итогового анализа).
11. **Артефакты.** `artifacts/` и `artifacts_quick/`, `onegin.txt` создаются в рабочей папке; checkpoint-файлы `.pt` не стоит коммитить.
