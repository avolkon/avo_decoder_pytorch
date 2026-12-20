"""Локальные CPU-тесты собранного ноутбука и решений TODO.

Тест выполняет все кодовые ячейки собранного ноутбука по порядку в одном
пространстве имён (как «Выполнить все» в Colab) во временной папке.
Ячейка параметров переключается в QUICK_RUN = True только в памяти теста.
Затем проверяется, что model.eval() выключает dropout при dropout=0.1.

Запуск: python src/test_todo_cpu.py [--corpus путь/к/onegin.txt]
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks' / 'avo_decoder_pytorch.ipynb'
CONFIGS = ('baseline', 'rmsnorm', 'swiglu', 'rope')


def code_cells(path):
    """Возвращает список (номер, исходный код) кодовых ячеек ноутбука."""
    nb = json.loads(path.read_text(encoding='utf-8'))
    return [(i, ''.join(c['source'])) for i, c in enumerate(nb['cells'])
            if c['cell_type'] == 'code']


def run_notebook(workdir, quick=True):
    """Исполняет ячейки ноутбука по порядку и возвращает пространство имён."""
    namespace = {'__name__': '__main__'}
    previous = Path.cwd()
    os.chdir(workdir)
    try:
        for index, src in code_cells(NOTEBOOK):
            if index == 13 and quick:
                assert 'QUICK_RUN = False' in src
                src = src.replace('QUICK_RUN = False', 'QUICK_RUN = True')
            started = time.perf_counter()
            exec(compile(src, f'<cell {index}>', 'exec'), namespace)
            print(f'--- ячейка {index} OK '
                  f'({time.perf_counter() - started:.1f} с)', flush=True)
    finally:
        os.chdir(previous)
    return namespace


def check_eval_disables_dropout(ns):
    """В eval() логиты и greedy детерминированы при dropout=0.1."""
    torch = ns['torch']
    for name, overrides in (
        ('baseline', {}),
        ('rmsnorm', dict(norm_type='rmsnorm')),
        ('swiglu', dict(norm_type='rmsnorm', ffn_type='swiglu')),
        ('rope', dict(norm_type='rmsnorm', ffn_type='swiglu',
                      pos_type='rope')),
    ):
        torch.manual_seed(0)
        config = dict(ns['BASE_CONFIG'], dropout=0.1, **overrides)
        model = ns['DecoderLM'](config).to(ns['DEVICE'])
        ids = torch.randint(ns['V'], (2, config['max_seq_len']),
                            device=ns['DEVICE'])
        # Контроль: в train() dropout действительно работает
        model.train()
        with torch.no_grad():
            assert not torch.equal(model(ids), model(ids)), name
        model.eval()
        with torch.no_grad():
            first, second = model(ids), model(ids)
        assert torch.equal(first, second), f'{name}: логиты в eval()'
        # После generate модель остаётся в eval() и даёт тот же greedy
        model.train()
        prefix = ids[:1, :5]
        a = ns['generate'](model, prefix, 20, temperature=0)
        model.train()
        b = ns['generate'](model, prefix, 20, temperature=0)
        assert torch.equal(a, b), f'{name}: greedy недетерминирован'
        assert a.shape == (1, 25) and torch.equal(a[:, :5], prefix)
        print(f'dropout=0.1, {name}: train() стохастичен, eval() '
              f'детерминирован, greedy совпал')


def check_artifacts(ns):
    """Проверяет таблицу, кривые, сэмплы и checkpoint всех конфигураций."""
    artifacts = Path(ns['ARTIFACTS_ABS'])
    rows = (artifacts / 'results.csv').read_text(encoding='utf-8')
    names = [line.split(',')[0] for line in rows.splitlines()[1:]]
    assert names == list(CONFIGS), names
    assert (artifacts / 'loss_curves.png').stat().st_size > 0
    samples = json.loads((artifacts / 'samples.json').read_text('utf-8'))
    assert len(samples) == 16, len(samples)
    for name in CONFIGS:
        assert (artifacts / f'{name}.pt').exists(), name
        history = json.loads(
            (artifacts / f'{name}_history.json').read_text('utf-8'))
        assert [r['step'] for r in history] == [0, 10, 20], name
    params = {s['name']: s['parameters'] for s in ns['summaries']}
    print('results.csv:', rows.strip().replace('\n', ' | '))
    print('Параметры:', params)
    print('Артефакты: 4 checkpoint, 4 истории, results.csv, '
          'loss_curves.png, samples.json (16 продолжений)')


def main():
    """Готовит папку с корпусом, исполняет ноутбук и доп. проверки."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', default=None)
    args = parser.parse_args()
    workdir = Path(tempfile.mkdtemp(prefix='decoder_cpu_'))
    if args.corpus:
        shutil.copy(args.corpus, workdir / 'onegin.txt')
    started = time.perf_counter()
    ns = run_notebook(workdir, quick=True)
    ns['ARTIFACTS_ABS'] = str(workdir / ns['ARTIFACTS'])
    check_eval_disables_dropout(ns)
    check_artifacts(ns)
    print(f'Все CPU-тесты пройдены за '
          f'{time.perf_counter() - started:.0f} с; папка {workdir}')


if __name__ == '__main__':
    main()
