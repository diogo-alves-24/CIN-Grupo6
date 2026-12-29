"""Treina sequencialmente as redes com e sem ajuda temporal.

python treinar_todas.py --geracoes 30 --populacao 50 --duracao 200 --processos 4

Um treino termina antes de começar o seguinte. Cada treino usa no máximo o
número de processos indicado. Os parâmetros comuns são passados explicitamente
a todos os subprocessos; cada arquitetura conserva a sua configuração estrutural.
Não executa avaliações finais, testes ou a interface gráfica automaticamente.
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from simulacao.protocolo import PERFIS_TREINO
from simulacao.config_neat import TIPOS_REDE
from simulacao.variantes import AJUDAS, VERSAO_ABLACAO
from simulacao.caminhos import (PROJETO as PASTA, CONFIGURACOES, FICHEIROS_CONFIG,
                                MODELOS, nova_pasta, pasta_variante)


def instante():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def guardar_manifesto(caminho, dados):
    temporario = caminho.with_name(caminho.name + '.tmp')
    temporario.write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding='utf-8')
    temporario.replace(caminho)


def parar_processo(processo):
    if processo.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(processo.pid, signal.SIGINT)
        else:
            processo.terminate()
    except ProcessLookupError:
        return
    try:
        processo.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'posix':
                os.killpg(processo.pid, signal.SIGKILL)
            else:
                processo.kill()
        except ProcessLookupError:
            pass
        processo.wait()


def executar(comando, ficheiro_log):
    """Mostra o progresso no terminal e escreve a mesma saída num log próprio."""
    ambiente = dict(os.environ, PYTHONUNBUFFERED='1')
    with ficheiro_log.open('w', encoding='utf-8') as log:
        log.write('$ ' + shlex.join(comando) + '\n')
        log.flush()
        processo = subprocess.Popen(comando, cwd=PASTA, env=ambiente,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1,
                                    start_new_session=(os.name == 'posix'))
        try:
            for linha in processo.stdout:
                print(linha, end='', flush=True)
                log.write(linha)
                log.flush()
            return processo.wait()
        except BaseException:
            parar_processo(processo)
            raise
        finally:
            processo.stdout.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geracoes', type=int, default=30)
    p.add_argument('--populacao', type=int, default=50)
    p.add_argument('--duracao', type=float, default=200.0)
    p.add_argument('--processos', type=int, default=4)
    p.add_argument('--sementes', type=int, nargs='+', default=[101, 102, 103, 104])
    p.add_argument('--semente-evolucao', type=int, default=2026)
    p.add_argument('--redes', choices=TIPOS_REDE, nargs='+', default=list(TIPOS_REDE))
    p.add_argument('--ajudas', choices=AJUDAS, nargs='+', default=list(AJUDAS))
    p.add_argument('--pasta-saida', type=Path, default=None,
                   help='Pasta nova ou vazia. Por omissão cria modelos/treinos/lote_DATA_HORA.')
    p.add_argument('--continuar-em-erro', action='store_true',
                   help='Se um treino falhar, regista o erro e tenta os seguintes; no final devolve erro.')
    a = p.parse_args()
    if (a.geracoes < 1 or a.populacao < 4 or a.processos < 1
            or not math.isfinite(a.duracao) or a.duracao <= 0):
        p.error('Gerações >= 1, população >= 4, processos >= 1 e duração positiva e finita.')
    redes = list(dict.fromkeys(a.redes))
    ajudas = list(dict.fromkeys(a.ajudas))
    sementes = list(dict.fromkeys(a.sementes))
    saida = (a.pasta_saida.resolve() if a.pasta_saida is not None
             else nova_pasta(MODELOS / 'treinos', 'lote'))
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        p.error(f'A pasta {saida} não está vazia. Escolhe outra para preservar os treinos existentes.')
    saida.mkdir(parents=True, exist_ok=True)
    configuracoes = {tipo: (CONFIGURACOES / FICHEIROS_CONFIG[tipo]).read_bytes() for tipo in redes}
    pasta_configs = saida / 'configuracoes_iniciais'
    pasta_configs.mkdir()
    for tipo, conteudo in configuracoes.items():
        (pasta_configs / FICHEIROS_CONFIG[tipo]).write_bytes(conteudo)
    comuns = dict(perfis=list(PERFIS_TREINO), geracoes=a.geracoes, populacao=a.populacao, duracao=a.duracao,
                  processos=a.processos, sementes=sementes, semente_evolucao=a.semente_evolucao)
    (saida / 'logs').mkdir()
    execucoes = []
    for tipo in redes:
        for ajuda in ajudas:
            variante = pasta_variante(tipo, ajuda, Path('.'))
            comando = [sys.executable, '-u', str(PASTA / 'treinar.py'),
                       '--rede', tipo, '--ajuda', ajuda,
                       '--geracoes', str(a.geracoes), '--populacao', str(a.populacao),
                       '--duracao', str(a.duracao), '--processos', str(a.processos),
                       '--semente-evolucao', str(a.semente_evolucao),
                       '--pasta-saida', str(saida), '--sementes', *map(str, sementes)]
            execucoes.append(dict(rede=tipo, ajuda_temporal=ajuda, estado='pendente',
                                 comando=comando, log=f'logs/treino_{tipo}_{ajuda}_ajuda.log',
                                 modelo=(variante / 'genoma.pkl').as_posix(),
                                 historico=(variante / 'historico.json').as_posix(),
                                 configuracao=(variante / 'config.ini').as_posix()))
    dados = dict(versao='treino_sequencial_v1', versao_ablacao=VERSAO_ABLACAO,
                 inicio=instante(), estado='em_execucao', parametros_comuns=comuns,
                 pasta_saida=str(saida), execucoes=execucoes)
    manifesto = saida / 'manifesto_treino.json'
    guardar_manifesto(manifesto, dados)
    print(f'{len(execucoes)} treinos sequenciais | saída: {saida}', flush=True)
    print(f'Cada treino: {a.geracoes * a.populacao * len(sementes) * len(PERFIS_TREINO)} episódios; '
          f'até {a.processos} processos de avaliação.', flush=True)
    falhou = False
    for indice, execucao in enumerate(execucoes, 1):
        execucao.update(estado='em_execucao', inicio=instante())
        guardar_manifesto(manifesto, dados)
        print(f"\n[{indice}/{len(execucoes)}] {execucao['rede']} | "
              f"{execucao['ajuda_temporal']} ajuda temporal", flush=True)
        inicio = time.monotonic()
        try:
            tipo = execucao['rede']
            if (CONFIGURACOES / FICHEIROS_CONFIG[tipo]).read_bytes() != configuracoes[tipo]:
                raise ValueError('A configuração foi alterada durante o lote. Usa uma pasta nova para outro conjunto de parâmetros.')
            codigo = executar(execucao['comando'], saida / execucao['log'])
            # Confere apenas se o subprocesso produziu os artefactos esperados;
            # não carrega modelos nem executa inferência/avaliação adicional.
            em_falta = [execucao[k] for k in ('modelo', 'historico', 'configuracao')
                        if not (saida / execucao[k]).is_file()]
            if codigo == 0 and em_falta:
                raise RuntimeError(f'O treino terminou sem os ficheiros esperados: {em_falta}')
            execucao.update(codigo_saida=codigo, estado='concluido' if codigo == 0 else 'erro')
            if codigo != 0:
                execucao['erro'] = f'Subprocesso terminou com código {codigo}; consultar o log.'
        except KeyboardInterrupt:
            execucao.update(estado='interrompido', fim=instante(), segundos=time.monotonic()-inicio)
            dados.update(estado='interrompido', fim=instante())
            guardar_manifesto(manifesto, dados)
            print(f'\nInterrompido. Os treinos anteriores estão em {saida}', flush=True)
            return 130
        except Exception as erro:
            execucao.update(estado='erro', erro=str(erro), codigo_saida=1)
        execucao.update(fim=instante(), segundos=time.monotonic()-inicio)
        guardar_manifesto(manifesto, dados)
        if execucao['estado'] != 'concluido':
            falhou = True
            print(f"ERRO: {execucao.get('erro', 'consultar log')}", flush=True)
            if not a.continuar_em_erro:
                break
    dados.update(estado='erro' if falhou else 'concluido', fim=instante())
    guardar_manifesto(manifesto, dados)
    concluidos = sum(e['estado'] == 'concluido' for e in execucoes)
    print(f'\nConcluídos: {concluidos}/{len(execucoes)}. Manifesto: {manifesto}', flush=True)
    if not falhou:
        avaliar = [sys.executable, str(PASTA / 'avaliar.py'), '--redes', *redes,
                   '--ajudas', *ajudas, '--pasta-modelos', str(saida),
                   '--duracao', '300',
                   '--processos', str(a.processos), '--saida', str(saida / 'avaliacao')]
        print('Para avaliar depois (não é executado automaticamente):\n' + shlex.join(avaliar))
        print('Para visualizar:\n' + shlex.join([
            sys.executable, str(PASTA / 'main.py'), '--pasta-modelos', str(saida)]))
    return 1 if falhou else 0


if __name__ == '__main__':
    raise SystemExit(main())
