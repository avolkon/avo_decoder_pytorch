"""Сборка сдаваемого ноутбука из шаблона и решений TODO с проверками.

Готовые ячейки шаблона копируются без изменений. В восемь TODO-ячеек
подставляется код из src/todo_blocks.py; строки шаблона в этих ячейках
(кроме строк TODO, raise NotImplementedError и заготовок "= ...")
сохраняются в исходном порядке.

Запуск: python src/build_notebook.py [--check-only]
"""
import ast
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'notebooks' / 'starter_template.ipynb'
BLOCKS = ROOT / 'src' / 'todo_blocks.py'
OUTPUT = ROOT / 'notebooks' / 'avo_decoder_pytorch.ipynb'

# Номер TODO-ячейки шаблона -> имя определения в todo_blocks.py
TODO_CELLS = {
    17: 'CausalSelfAttention',
    19: 'DecoderBlock',
    20: 'DecoderLM',
    24: 'train_step',
    27: 'RMSNorm',
    28: 'SwiGLU',
    29: 'apply_rope',
    33: 'generate',
}
REMOVED = re.compile(
    r"^\s*(# TODO \d|raise NotImplementedError|self\.\w+ = \.\.\.$)"
)
FORBIDDEN = re.compile(
    r"avo_decoder_pytorch|github|gitverse|todo_blocks|\bsrc\b|"
    r"sys\.path|NotImplementedError|# @title",
    re.IGNORECASE,
)


def cell_text(cell):
    """Возвращает исходный текст ячейки одной строкой."""
    src = cell['source']
    return ''.join(src) if isinstance(src, list) else src


def extract_blocks():
    """Возвращает словарь имя -> исходный код определения из модуля."""
    text = BLOCKS.read_text(encoding='utf-8')
    lines = text.splitlines()
    blocks = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            first = min([node.lineno]
                        + [d.lineno for d in node.decorator_list])
            blocks[node.name] = '\n'.join(lines[first - 1:node.end_lineno])
    return blocks


def kept_template_lines(src):
    """Значимые строки шаблона, которые обязаны остаться в TODO-ячейке."""
    return [ln for ln in src.splitlines()
            if ln.strip() and not REMOVED.match(ln)]


def is_subsequence(needle, haystack):
    """Проверяет, что строки needle идут в haystack в том же порядке."""
    it = iter(haystack)
    return all(any(line == other for other in it) for line in needle)


def build():
    """Собирает ноутбук и возвращает пару (шаблон, результат)."""
    template = json.loads(TEMPLATE.read_text(encoding='utf-8'))
    blocks = extract_blocks()
    result = copy.deepcopy(template)
    for index, name in TODO_CELLS.items():
        cell = result['cells'][index]
        old = cell_text(template['cells'][index])
        assert 'TODO' in old, (index, 'ожидалась TODO-ячейка')
        new = blocks[name] + ('\n' if old.endswith('\n') else '')
        cell['source'] = new.splitlines(keepends=True)
        cell['outputs'] = []
        cell['execution_count'] = None
    return template, result


def check(template, result):
    """Статические проверки собранного ноутбука; возвращает список ошибок."""
    errors = []
    t_cells, r_cells = template['cells'], result['cells']
    if len(t_cells) != len(r_cells):
        errors.append('число ячеек отличается от шаблона')
    same = 0
    for i, (t, r) in enumerate(zip(t_cells, r_cells)):
        t_src, r_src = cell_text(t), cell_text(r)
        if t['cell_type'] != r['cell_type']:
            errors.append(f'ячейка {i}: другой тип')
        if i not in TODO_CELLS:
            if t_src != r_src or t.get('metadata') != r.get('metadata'):
                errors.append(f'ячейка {i}: готовая ячейка изменена')
            else:
                same += 1
            continue
        template_lines = set(t_src.splitlines())
        if not is_subsequence(kept_template_lines(t_src),
                              r_src.splitlines()):
            errors.append(f'ячейка {i}: потеряны строки шаблона')
        for n, line in enumerate(r_src.splitlines(), 1):
            if line not in template_lines and len(line) > 79:
                errors.append(f'ячейка {i}, строка {n}: {len(line)} > 79')
        if FORBIDDEN.search(r_src):
            errors.append(f'ячейка {i}: запрещённый фрагмент')
    for i, r in enumerate(r_cells):
        if r['cell_type'] != 'code':
            continue
        src = cell_text(r)
        try:
            ast.parse(src)
        except SyntaxError as exc:
            errors.append(f'ячейка {i}: синтаксис {exc}')
        if r.get('outputs') or r.get('execution_count'):
            errors.append(f'ячейка {i}: есть сохранённые выводы')
    if not re.search(r'^QUICK_RUN = False$', cell_text(r_cells[13]), re.M):
        errors.append('ячейка 13: QUICK_RUN не False')
    whole = json.dumps(result, ensure_ascii=False)
    for pattern in ('todo_blocks', 'sys.path', 'avo_decoder_pytorch',
                    'github.com/avolkon', 'import src', 'from src'):
        if pattern in whole:
            errors.append(f'в ноутбуке найдено: {pattern}')
    print(f'Готовых ячеек совпало с шаблоном: {same} из '
          f'{len(t_cells) - len(TODO_CELLS)}; TODO-ячеек: {len(TODO_CELLS)}')
    return errors


def main():
    """Точка входа: сборка, проверка и запись ноутбука."""
    template, result = build()
    errors = check(template, result)
    if '--check-only' in sys.argv:
        on_disk = json.loads(OUTPUT.read_text(encoding='utf-8'))
        errors += check(template, on_disk)
    else:
        OUTPUT.write_text(
            json.dumps(result, ensure_ascii=False, indent=1) + '\n',
            encoding='utf-8',
        )
        print('Записан', OUTPUT.relative_to(ROOT))
    for error in errors:
        print('ОШИБКА:', error)
    print('Статическая проверка:', 'OK' if not errors else 'FAIL')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
