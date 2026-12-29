"""Treino próprio de NEAT feedforward, NEAT recorrente ou MLP fixa, com/sem ajuda.

    python treinar.py --rede neat --geracoes 40 --populacao 50 --duracao 180 --processos 4
    python treinar.py --rede mlp --geracoes 40 --populacao 50 --duracao 180 --processos 4

    python treinar.py --rede neat_recorrente --geracoes 40 --populacao 50 --duracao 180 --processos 4
    python treinar.py --rede neat_recorrente --ajuda sem --geracoes 30 --duracao 200 --processos 4

Mesmos sensores, saídas, fitness, sementes e seleção para as três arquiteturas.
NEAT evolui a topologia; MLP evolui apenas pesos/vieses de uma rede densa fixa.
Os modelos e históricos são separados. Não há validação durante o treino;
confirma a generalização com avaliar.py em sementes nunca usadas.
"""
import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path
from simulacao.config_neat import TIPOS_REDE, VERSAO_MOTOR
from simulacao.controladores import MODO_POR_VARIANTE
from simulacao.variantes import AJUDAS, VERSAO_ABLACAO, validar_ajuda
import numpy as np
from simulacao.protocolo import PERFIS_TREINO, ambiente, codigo
from simulacao.avaliacao import _tarefa, VERSAO_AVALIACAO
from simulacao.evolucao import criar_populacao
from simulacao.rede_neuronal import guardar_genoma, resumo_genoma
from simulacao.caminhos import MODELOS, nova_pasta, pasta_variante

# Constantes fixas (editar aqui se for preciso, não por linha de comandos).
SEMENTES_TREINO = (101, 102, 103, 104)   # por omissão; 101..104 % 4 -> os 4 cenários, uma vez cada
CENARIO = 'variado'
PASSO = 0.05
PESO_PIORES = 0.20
FRACAO_PIORES = 0.25
SEMENTE_NEAT = 2026


class Progresso:
    """Imprime o progresso, guarda o melhor genoma e o histórico."""

    def __init__(self, geracoes, estado, chave_neutro, arquivo_genoma, arquivo_historico, parametros):
        self.arquivo_genoma = arquivo_genoma
        self.arquivo_historico = arquivo_historico
        self.parametros = parametros
        self.geracoes = geracoes
        self.estado = estado
        self.chave_neutro = chave_neutro
        self.historico = []
        self.melhor_fitness = -float('inf')
        self.t0 = time.time()
        self.geracao = 0

    def start_generation(self, generation):
        self.geracao = generation + 1

    def post_evaluate(self, config, population, species, best):
        fitness = np.array([g.fitness for g in population.values()])
        m = self.estado['metricas'][best.key]
        limiar = config.species_set_config.compatibility_threshold
        if best.fitness > self.melhor_fitness:
            self.melhor_fitness = best.fitness
            guardar_genoma(self.arquivo_genoma, best, fitness=float(best.fitness),
                           geracao=self.geracao, entregues=m['entregues'], parametros=self.parametros)
        linha = dict(geracao=self.geracao, melhor=float(best.fitness),
                     media=float(fitness.mean()), melhor_global=float(self.melhor_fitness),
                     especies=len(species.species),
                     tamanhos_especies=sorted((len(s.members) for s in species.species.values()),
                                              reverse=True),
                     limiar_compatibilidade=float(limiar),
                     nos_ocultos=sum(1 for k in best.nodes if k >= 6),
                     conexoes_ativas=sum(1 for c in best.connections.values() if c.enabled),
                     conexoes_totais=len(best.connections),
                     metricas_melhor=m, segundos=time.time() - self.t0)
        if self.geracao == 1:
            neutro = self.estado['metricas'][self.chave_neutro]
            self.estado['referencia_neutro'] = neutro
            print(f"Genoma neutro (= RW + Feromonas) nas sementes de treino: fitness "
                  f"{neutro['fitness_robusta']:.1f} | entregas {neutro['entregues']:.1f} "
                  f"| energia {neutro['energia']:.0f}", flush=True)
        linha['parametros'] = self.parametros
        linha['referencia_neutro'] = self.estado.get('referencia_neutro')
        self.historico.append(linha)
        self.arquivo_historico.write_text(json.dumps(self.historico, indent=2), encoding='utf-8')
        print(f"Ger {self.geracao:>3}/{self.geracoes} | melhor {best.fitness:8.1f} "
              f"média {fitness.mean():8.1f} | entregas {m['entregues']:.1f} "
              f"cobertura {100 * m['cobertura']:.1f}% energia {m['energia']:.0f} "
              f"transporte {m['t_transp_entregues']:.1f}s "
              f"| esp {len(species.species)} (limiar {limiar:.4f}) "
              f"| rede {resumo_genoma(best)} | {time.time() - self.t0:.0f}s", flush=True)


def treinar(geracoes, populacao, duracao, processos, sementes=SEMENTES_TREINO,
            tipo_rede='neat', pasta_saida=None, semente_evolucao=SEMENTE_NEAT,
            ajuda_temporal='com'):
    validar_ajuda(ajuda_temporal)
    sementes = tuple(dict.fromkeys(int(x) for x in sementes))   # sem repetidas, ordem mantida
    if geracoes < 1 or populacao < 4 or not np.isfinite(duracao) or duracao <= 0 or processos < 1 or not sementes:
        raise ValueError('Verifica gerações (>=1), população (>=4), duração (>0), '
                         'processos (>=1) e sementes (pelo menos uma).')
    pasta_saida = (Path(pasta_saida).resolve() if pasta_saida is not None
                   else nova_pasta(MODELOS / 'treinos', tipo_rede))
    variante = pasta_variante(tipo_rede, ajuda_temporal, pasta_saida)
    arquivo_genoma = variante / 'genoma.pkl'
    arquivo_historico = variante / 'historico.json'
    arquivo_config = variante / 'config.ini'
    if any(f.exists() for f in (arquivo_genoma, arquivo_historico, arquivo_config)):
        raise FileExistsError(f'Já existe um treino em {variante}. Escolhe outra --pasta-saida.')
    pop, config, chave_neutro = criar_populacao(populacao, semente_evolucao, tipo_rede, ajuda_temporal)
    variante.mkdir(parents=True, exist_ok=True)
    config.save(str(arquivo_config))
    parametros = dict(ajuda_temporal=ajuda_temporal, versao_ablacao=VERSAO_ABLACAO,
                      motor_evolutivo=VERSAO_MOTOR,
                      atualizacao_recorrente='sincrona_por_passo' if tipo_rede == 'neat_recorrente' else None,
                      ambiente=ambiente(), codigo_sha256=codigo(), perfis=list(PERFIS_TREINO),
                      num_agentes=18, ruido=0., falha=0., modo_fuga=False,
                      versao_avaliacao=VERSAO_AVALIACAO, rede=tipo_rede,
                      sementes=list(sementes), duracao=duracao,
                      passo=PASSO, cenario=CENARIO, populacao=populacao, geracoes=geracoes,
                      processos=processos, semente_evolucao=semente_evolucao,
                      peso_piores=PESO_PIORES, fracao_piores=FRACAO_PIORES,
                      configuracao=arquivo_config.read_text(encoding='utf-8'))
    modo = MODO_POR_VARIANTE[tipo_rede, ajuda_temporal]
    estado = {'metricas': {}}
    pop.add_reporter(Progresso(geracoes, estado, chave_neutro, arquivo_genoma,
                              arquivo_historico, parametros))
    pool = mp.Pool(processos) if processos > 1 else None

    def avaliar_geracao(genomas, _config):
        lista = [g for _, g in genomas]
        tarefas = [(g, list(sementes), duracao, PASSO, modo,
                    PESO_PIORES, FRACAO_PIORES, CENARIO, PERFIS_TREINO) for g in lista]
        # O motor possui RNG privado. Restaura-se também o RNG global do
        # chamador depois das simulações sequenciais.
        estado_aleatorio = random.getstate()
        try:
            resultados = (pool.map(_tarefa, tarefas, chunksize=1) if pool
                          else [_tarefa(t) for t in tarefas])
        finally:
            random.setstate(estado_aleatorio)
        estado['metricas'] = {}
        for g, m in zip(lista, resultados):
            g.fitness = float(m['fitness_robusta'])
            estado['metricas'][g.key] = m

    print(f'{tipo_rede.upper()} | {ajuda_temporal} ajuda temporal | população {populacao} | {geracoes} gerações | {duracao:.0f} s por '
          f'simulação | {len(sementes)} sementes por genoma {list(sementes)} '
          f'({populacao * len(sementes) * len(PERFIS_TREINO)} simulações por geração) | {processos} processo(s)',
          flush=True)
    try:
        pop.run(avaliar_geracao, geracoes)
    except BaseException:
        if pool is not None:
            pool.terminate()
        raise
    finally:
        if pool is not None:
            pool.close(); pool.join()
    print(f'Melhor genoma guardado em {arquivo_genoma}', flush=True)
    print(f'Avalia em sementes nunca usadas com --redes {tipo_rede} --ajudas {ajuda_temporal} '
          f'e --pasta-modelos apontado para {pasta_saida.resolve()}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Evolução própria de NEAT, NEAT recorrente e MLP')
    p.add_argument('--rede', choices=TIPOS_REDE, default='neat')
    p.add_argument('--ajuda', choices=AJUDAS, default='com',
                   help='Com ou sem os seis indicadores temporais explícitos nas entradas.')
    p.add_argument('--pasta-saida', type=Path, help='Pasta do lote. Por omissão usa modelos/treinos/.')
    p.add_argument('--semente-evolucao', type=int, default=SEMENTE_NEAT)
    p.add_argument('--geracoes', type=int, default=40)
    p.add_argument('--populacao', type=int, default=50)
    p.add_argument('--duracao', type=float, default=180.0)
    p.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--sementes', type=int, nargs='+', default=list(SEMENTES_TREINO),
                   help='sementes de treino (por omissão 101 102 103 104); cada uma custa '
                        'uma simulação por genoma e geração')
    a = p.parse_args()
    treinar(a.geracoes, a.populacao, a.duracao, a.processos, a.sementes,
            a.rede, a.pasta_saida, a.semente_evolucao, a.ajuda)
