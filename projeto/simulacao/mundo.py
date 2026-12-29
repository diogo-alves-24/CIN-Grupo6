import math
import random
from simulacao.fisica import Contactos, Movimento, distribuir, PASSO_MAX
from simulacao.rede_neuronal import criar_rede, tipo_genoma
from simulacao.variantes import ajuda_genoma
import pygame
from simulacao.configuracao import (NUM_AGENTES, NUM_RECURSOS, POSICAO_NINHO,
    RAIO_NINHO, LARGURA, ALTURA, TAMANHO_REGIAO_COBERTURA)
from simulacao.agente import Agente, Obstaculo, Recurso
from simulacao.feromonas import GrelhaFeromonas
from simulacao.controladores import MODOS, MODOS_NEURONAIS, REDE_POR_MODO, AJUDA_POR_MODO
from simulacao.experiencias import criar_obstaculos_teste, PerturbadorSensores, PERFIS_OBSTACULOS

CENARIOS = ('proximo', 'agrupado', 'disperso', 'distante')


class Simulacao:
    def __init__(self, modo='Aleatório', semente=42, genoma=None, cenario='agrupado',
                 num_agentes=NUM_AGENTES, perfil_obstaculos='original', ruido=0.0, falha=0.0):
        if modo == 'Combinado':  # compatibilidade com scripts anteriores
            modo = 'RW + Feromonas'
        if modo not in MODOS: raise ValueError('Modo desconhecido')
        if cenario not in (*CENARIOS, 'variado'):
            raise ValueError(f'Cenário desconhecido: {cenario}')
        self.cenario = CENARIOS[int(semente) % len(CENARIOS)] if cenario == 'variado' else cenario
        if not isinstance(num_agentes, int) or num_agentes < 1:
            raise ValueError('O número de agentes tem de ser inteiro e positivo.')
        if perfil_obstaculos not in PERFIS_OBSTACULOS:
            raise ValueError('Perfil de obstáculos desconhecido.')
        PerturbadorSensores(semente, 0, ruido, falha)  # valida os intervalos
        self.semente = int(semente)
        self.perfil_obstaculos = perfil_obstaculos
        self.ruido, self.falha = float(ruido), float(falha)
        self.rng = random.Random(self.semente)
        self.modo = modo
        self.genoma = genoma
        if modo in MODOS_NEURONAIS and genoma is None:
            raise ValueError('É necessário carregar um genoma treinado.')
        if modo in MODOS_NEURONAIS and tipo_genoma(genoma) != REDE_POR_MODO[modo]:
            raise ValueError('O genoma não corresponde ao modo neuronal escolhido.')
        if modo in MODOS_NEURONAIS and ajuda_genoma(genoma) != AJUDA_POR_MODO[modo]:
            raise ValueError('O modelo não foi treinado com a variante de ajuda selecionada.')
        rede = criar_rede(genoma) if modo in MODOS_NEURONAIS else None

        def rede_do_agente():
            # Parâmetros podem ser partilhados; memória recorrente nunca.
            # A criação/reinicialização de Simulacao começa com estados a zero.
            return rede.nova_instancia() if rede is not None else None
        self.obstaculos = self._criar_obstaculos()
        self.agentes = [
            Agente(i, modo, rede_do_agente(), random.Random(f'agente:{self.semente}:{i}'))
            for i in range(num_agentes)
        ]
        self.recursos = self._criar_recursos()
        self.obstaculos = criar_obstaculos_teste(self.obstaculos, self.recursos,
                                               perfil_obstaculos, self.semente)
        distribuir(self.agentes, self.obstaculos, self.recursos, self.semente)
        self.contactos = Contactos(self.agentes)
        self.movimento = Movimento(self.obstaculos, self.semente) if perfil_obstaculos == 'moveis' else None
        self.turno = 0
        if ruido or falha:
            for agente in self.agentes:
                agente.perturbador = PerturbadorSensores(self.semente, agente.numero, ruido, falha)
        # Cobertura é métrica GLOBAL do avaliador. Nunca é dada às redes.
        self.regioes_visitadas = set()
        self.colunas_regioes = math.ceil(LARGURA / TAMANHO_REGIAO_COBERTURA)
        self.linhas_regioes = math.ceil(ALTURA / TAMANHO_REGIAO_COBERTURA)
        self.total_regioes = self.colunas_regioes * self.linhas_regioes
        self._registar_cobertura()
        self.feromonas = GrelhaFeromonas()
        self.tempo_decorrido = 0.0
        self.terminada = False
        self.tempo_final = 0.0
        self.velocidade_simulacao = 1
        self.em_pausa = False
        self.mostrar_sensores = False
        self.mostrar_feromonas = True
        self.tipo_feromona = 'ambas'
        self.mostrar_painel = True

    def _criar_obstaculos(self):
        if self.cenario == 'proximo':
            return []
        if self.cenario == 'distante':
            dados = [(300, 205, 58), (790, 205, 63), (300, 545, 65),
                     (790, 535, 55), (550, 160, 40), (550, 575, 38)]
        else:
            # Mantém o mapa da versão anterior no cenário agrupado.
            dados = [(275, 195, 48), (820, 185, 58), (265, 535, 58),
                     (825, 550, 48), (550, 170, 29)]
        return [Obstaculo(pygame.Vector2(x, y), raio) for x, y, raio in dados]

    def _posicao_recurso_valida(self, posicao):
        if posicao.distance_to(POSICAO_NINHO) < RAIO_NINHO + 100: return False
        return all(posicao.distance_to(o.centro) >= o.raio + 20 for o in self.obstaculos)

    def _criar_recursos(self):
        grupos = ([pygame.Vector2(125, 105), pygame.Vector2(975, 110),
                   pygame.Vector2(130, 630), pygame.Vector2(970, 625)]
                  if self.cenario != 'distante' else
                  [pygame.Vector2(70, 65), pygame.Vector2(1030, 65),
                   pygame.Vector2(70, 675), pygame.Vector2(1030, 675)])
        resultado = []
        for i in range(NUM_RECURSOS):
            for _ in range(400):
                if self.cenario == 'proximo':
                    angulo = self.rng.uniform(0, math.tau)
                    raio = self.rng.uniform(160, 245)
                    candidata = POSICAO_NINHO + pygame.Vector2(
                        math.cos(angulo) * raio, math.sin(angulo) * raio)
                elif self.cenario == 'disperso':
                    candidata = pygame.Vector2(self.rng.uniform(25, LARGURA - 25),
                                               self.rng.uniform(25, ALTURA - 25))
                else:
                    centro = grupos[i % len(grupos)]
                    candidata = pygame.Vector2(centro.x + self.rng.gauss(0, 42),
                                               centro.y + self.rng.gauss(0, 42))
                if (20 < candidata.x < LARGURA-20 and 20 < candidata.y < ALTURA-20
                        and self._posicao_recurso_valida(candidata)):
                    resultado.append(Recurso(candidata))
                    break
            else: raise RuntimeError('Não foi possível posicionar um recurso.')
        return resultado

    def _registar_cobertura(self):
        """Uma célula só conta uma vez, por mais voltas que o enxame dê."""
        for agente in self.agentes:
            coluna = min(self.colunas_regioes - 1,
                         max(0, int(agente.posicao.x // TAMANHO_REGIAO_COBERTURA)))
            linha = min(self.linhas_regioes - 1,
                        max(0, int(agente.posicao.y // TAMANHO_REGIAO_COBERTURA)))
            self.regioes_visitadas.add((coluna, linha))

    @property
    def cobertura(self):
        """Fração das regiões diferentes visitadas pelo enxame, entre 0 e 1."""
        return len(self.regioes_visitadas) / self.total_regioes

    def atualizar(self, delta_tempo):
        if self.em_pausa or self.terminada: return
        if not math.isfinite(delta_tempo) or delta_tempo <= 0:
            raise ValueError('Passo inválido.')
        while delta_tempo > PASSO_MAX + 1e-12 and not self.terminada:
            self._passo(PASSO_MAX)
            delta_tempo -= PASSO_MAX
        if not self.terminada:
            self._passo(delta_tempo)

    def _passo(self, delta_tempo):
        self.tempo_decorrido += delta_tempo
        if self.movimento:
            self.movimento.avancar(delta_tempo, self.obstaculos, self.recursos, self.agentes)
        self.feromonas.atualizar(delta_tempo)
        n = len(self.agentes)
        for i in range(n):
            agente = self.agentes[(self.turno+i) % n]
            agente.atualizar(delta_tempo, self.recursos, self.obstaculos,
                             self.feromonas, self.contactos)
        self.contactos.fechar_passo()
        self.turno = (self.turno + 1) % n
        self._registar_cobertura()

        if sum(a.entregas for a in self.agentes) == len(self.recursos):
            self.terminada = True
            self.tempo_final = self.tempo_decorrido
