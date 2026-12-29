"""Compara os registos de duas avaliações sem executar o simulador."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

TEMPOS_PC = {'tempo_cpu', 'tempo_real', 'cpu_por_segundo_simulado'}
CHAVE = ('modo', 'condicao', 'semente')


def indexar(dados):
    indice = {}
    for linha in dados['simulacoes']:
        chave = tuple(linha[k] for k in CHAVE)
        if chave in indice:
            raise ValueError(f'Ensaio duplicado: {chave}')
        indice[chave] = linha
    if not indice:
        raise ValueError('Sem episódios.')
    return indice


def comparar(a, b, tolerancia=0.0):
    alteracoes = Counter()
    exemplos = []
    ia, ib = indexar(a), indexar(b)
    for chave in sorted(ia.keys() | ib.keys()):
        if chave not in ia or chave not in ib:
            alteracoes['episódios em falta'] += 1
            if len(exemplos) < 5:
                exemplos.append(str(chave))
            continue
        x, y = ia[chave], ib[chave]
        for k in sorted((x.keys() | y.keys()) - TEMPOS_PC):
            if k in x and k in y:
                if x[k] == y[k]:
                    continue
                if isinstance(x[k], float) and isinstance(y[k], float):
                    if math.isclose(x[k], y[k], rel_tol=0, abs_tol=tolerancia):
                        continue
            alteracoes[k] += 1
            if len(exemplos) < 5:
                exemplos.append(f'{chave} {k}: {x.get(k, "ausente")} / {y.get(k, "ausente")}')
    return alteracoes, exemplos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ficheiros', type=Path, nargs=2)
    parser.add_argument('--tolerancia', type=float, default=0.)
    args = parser.parse_args()
    if not math.isfinite(args.tolerancia) or args.tolerancia < 0:
        parser.error('Tolerância inválida.')
    a, b = [json.loads(p.read_text(encoding='utf-8')) for p in args.ficheiros]
    for k in ('ambiente','codigo_sha256','versao_avaliacao','passo','duracao','cenario','condicoes'):
        if a.get(k) != b.get(k):
            print(f'Aviso de contexto diferente: {k}')
    for modo in sorted(a['modelos'].keys() | b['modelos'].keys()):
        if a['modelos'].get(modo, {}).get('sha256') != b['modelos'].get(modo, {}).get('sha256'):
            print(f'Ficheiros de modelo diferentes (incluem metadados): {modo}')
    alteracoes, exemplos = comparar(a, b, args.tolerancia)
    print(f'{len(a["simulacoes"])} e {len(b["simulacoes"])} episódios, tolerância absoluta {args.tolerancia:g}')
    if alteracoes:
        print(dict(alteracoes))
        for linha in exemplos:
            print(linha)
        return 1
    print('Métricas simuladas coincidentes. Tempos do computador excluídos.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
