"""Treino evolutivo da rede que corrige a política Combinado, com neat-python.

    python treinar.py --geracoes 40 --populacao 50 --duracao 180 --processos 4
    python treinar.py ... --sementes 101 102 103 104 105 106 107 108   # opcional

Tudo o resto está fixo nas constantes abaixo e em neat_config.ini:
  * genoma NEAT (28 entradas locais, 6 saídas: 3 procura + 3 regresso), com
    topologia mínima inicial e crescimento por mutação estrutural;
  * o indivíduo 0 é o genoma neutro, que reproduz o Combinado;
  * fitness multiobjetivo (entregas, rapidez, cobertura, energia, colisões,
    bloqueios), igual para todos os controladores;
  * cada genoma é avaliado nas MESMAS sementes (por omissão 101-104, uma por
    cenário; mudam-se com --sementes) e a seleção usa 80 % da média + 20 % do
    pior quartil das simulações;
  * o melhor genoma de sempre é guardado em melhor_genoma.pkl.

Como o treino não tem conjunto de validação, o melhor genoma pode estar
ligeiramente sobreajustado às arenas das sementes de treino. O ganho real mede-se com
`python avaliar.py`, que usa sementes nunca vistas no treino.
"""
import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
import neat
import numpy as np
from simulacao.avaliacao import _tarefa
from simulacao.evolucao import criar_populacao
from simulacao.rede_neuronal import guardar_genoma, resumo_genoma

PASTA = Path(__file__).resolve().parent
ARQUIVO_GENOMA = PASTA / 'melhor_genoma.pkl'
ARQUIVO_HISTORICO = PASTA / 'historico_treino.json'

# Constantes fixas (editar aqui se for preciso, não por linha de comandos).
SEMENTES_TREINO = (101, 102, 103, 104)   # por omissão; 101..104 % 4 -> os 4 cenários, uma vez cada
CENARIO = 'variado'
PASSO = 0.05
PESO_PIORES = 0.20
FRACAO_PIORES = 0.25
SEMENTE_NEAT = 2026


class Progresso(neat.reporting.BaseReporter):
    """Imprime o progresso, guarda o melhor genoma e o histórico."""

    def __init__(self, geracoes, estado, chave_neutro):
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
            guardar_genoma(ARQUIVO_GENOMA, best, fitness=float(best.fitness),
                           geracao=self.geracao, entregues=m['entregues'])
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
            print(f"Genoma neutro (= Combinado) nas sementes de treino: fitness "
                  f"{neutro['fitness_robusta']:.1f} | entregas {neutro['entregues']:.1f} "
                  f"| energia {neutro['energia']:.0f}", flush=True)
        linha['referencia_neutro'] = self.estado.get('referencia_neutro')
        self.historico.append(linha)
        ARQUIVO_HISTORICO.write_text(json.dumps(self.historico, indent=2), encoding='utf-8')
        print(f"Ger {self.geracao:>3}/{self.geracoes} | melhor {best.fitness:8.1f} "
              f"média {fitness.mean():8.1f} | entregas {m['entregues']:.1f} "
              f"cobertura {100 * m['cobertura']:.1f}% energia {m['energia']:.0f} "
              f"| esp {len(species.species)} (limiar {limiar:.4f}) "
              f"| rede {resumo_genoma(best)} | {time.time() - self.t0:.0f}s", flush=True)


def treinar(geracoes, populacao, duracao, processos, sementes=SEMENTES_TREINO):
    sementes = tuple(dict.fromkeys(int(x) for x in sementes))   # sem repetidas, ordem mantida
    if geracoes < 1 or populacao < 4 or duracao <= 0 or processos < 1 or not sementes:
        raise ValueError('Verifica gerações (>=1), população (>=4), duração (>0), '
                         'processos (>=1) e sementes (pelo menos uma).')
    pop, config, chave_neutro = criar_populacao(populacao, SEMENTE_NEAT)
    estado = {'metricas': {}}
    pop.add_reporter(Progresso(geracoes, estado, chave_neutro))
    pool = mp.Pool(processos) if processos > 1 else None

    def avaliar_geracao(genomas, _config):
        lista = [g for _, g in genomas]
        tarefas = [(g, list(sementes), duracao, PASSO, 'Neuroevolução',
                    PESO_PIORES, FRACAO_PIORES, CENARIO) for g in lista]
        resultados = (pool.map(_tarefa, tarefas, chunksize=1) if pool
                      else [_tarefa(t) for t in tarefas])
        estado['metricas'] = {}
        for g, m in zip(lista, resultados):
            g.fitness = float(m['fitness_robusta'])
            estado['metricas'][g.key] = m

    print(f'neat-python | população {populacao} | {geracoes} gerações | {duracao:.0f} s por '
          f'simulação | {len(sementes)} sementes por genoma {list(sementes)} '
          f'({populacao * len(sementes)} simulações por geração) | {processos} processo(s)',
          flush=True)
    try:
        pop.run(avaliar_geracao, geracoes)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    print(f'Melhor genoma guardado em {ARQUIVO_GENOMA}', flush=True)
    print('Confirma o ganho em sementes NUNCA usadas: python avaliar.py', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Evoluir a rede neuronal com neat-python')
    p.add_argument('--geracoes', type=int, default=40)
    p.add_argument('--populacao', type=int, default=50)
    p.add_argument('--duracao', type=float, default=180.0)
    p.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--sementes', type=int, nargs='+', default=list(SEMENTES_TREINO),
                   help='sementes de treino (por omissão 101 102 103 104); cada uma custa '
                        'uma simulação por genoma e geração')
    a = p.parse_args()
    treinar(a.geracoes, a.populacao, a.duracao, a.processos, a.sementes)
