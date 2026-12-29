"""Visualização dos mesmos mapas e condições usados na avaliação da Semana 7."""
import argparse
import pygame
from simulacao.configuracao import LARGURA, ALTURA, FPS
from simulacao.mundo import Simulacao, CENARIOS
from simulacao.protocolo import VERSAO_AVALIACAO
from simulacao.desenho import desenhar, desenhar_resultado
from simulacao.controladores import MODOS, MODOS_NEURONAIS, NOMES_MODOS, VARIANTE_POR_MODO
from simulacao.rede_neuronal import (carregar_genoma, caminho_modelo,
                                     adicionar_argumentos_modelos, caminhos_modelos)
from simulacao.experiencias import PERFIS_OBSTACULOS, PERFIS_SENSORES

PASSO_SIMULACAO = .05
FICHEIROS_GENOMA = {modo: (caminho_modelo(tipo, ajuda), tipo, ajuda)
                    for modo, (tipo, ajuda) in VARIANTE_POR_MODO.items()}
TAMANHOS = (18, 10, 50, 200)


def criar_simulacao(indice, cenario='agrupado', semente=42, num_agentes=18,
                    perfil_obstaculos='original', ruido=0.0, falha=0.0):
    modo = MODOS[indice]
    genoma = None
    if modo in MODOS_NEURONAIS:
        ficheiro, tipo, ajuda = FICHEIROS_GENOMA[modo]
        if not ficheiro.exists():
            return None
        try:
            genoma, dados = carregar_genoma(ficheiro, tipo_esperado=tipo, ajuda_esperada=ajuda,
                                             devolver_metadados=True)
            if dados.get('parametros', {}).get('versao_avaliacao') != VERSAO_AVALIACAO:
                return None
        except ValueError:
            return None
    return Simulacao(modo, semente=semente, genoma=genoma, cenario=cenario,
                     num_agentes=num_agentes, perfil_obstaculos=perfil_obstaculos,
                     ruido=ruido, falha=falha)


def executar():
    parser = argparse.ArgumentParser(description='Visualizar mapas e condições da Semana 7')
    parser.add_argument('--semente', type=int, default=42)
    parser.add_argument('--cenario', choices=CENARIOS, default='agrupado')
    parser.add_argument('--agentes', type=int, default=18)
    parser.add_argument('--obstaculos', choices=PERFIS_OBSTACULOS, default='original')
    parser.add_argument('--sensores', choices=[p[0] for p in PERFIS_SENSORES], default='normal')
    adicionar_argumentos_modelos(parser)
    args = parser.parse_args()
    if args.agentes < 1:
        parser.error('Agentes deve ser positivo.')
    caminhos = caminhos_modelos(args)
    FICHEIROS_GENOMA.update({modo: (caminhos[tipo, ajuda], tipo, ajuda)
                           for modo, (tipo, ajuda) in VARIANTE_POR_MODO.items()})
    sensor = next(p for p in PERFIS_SENSORES if p[0] == args.sensores)
    condicoes = dict(cenario=args.cenario, semente=args.semente, num_agentes=args.agentes,
                     perfil_obstaculos=args.obstaculos, ruido=sensor[1], falha=sensor[2])
    pygame.init()
    ecra = pygame.display.set_mode((LARGURA, ALTURA))
    pygame.display.set_caption('Forrageamento Espacial — com e sem ajuda temporal')
    relogio = pygame.time.Clock()
    fonte = pygame.font.SysFont('arial', 21, bold=True)
    pequena = pygame.font.SysFont('arial', 17)
    estado, simulacao, mensagem = 'MENU', None, ''
    executando, acumulador = True, 0.0
    botoes = [pygame.Rect(80, 145, 450, 65), pygame.Rect(570, 145, 450, 65)]
    botoes += [pygame.Rect(80 if i < 3 else 570, 235 + (i % 3)*90, 450, 65)
               for i in range(6)]
    while executando:
        delta = min(relogio.tick(FPS) / 1000.0, .05)
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                executando = False
            elif estado == 'MENU':
                escolha = None
                if evento.type == pygame.KEYDOWN:
                    if evento.key == pygame.K_ESCAPE:
                        executando = False
                    elif pygame.K_1 <= evento.key < pygame.K_1 + len(MODOS):
                        escolha = evento.key-pygame.K_1
                elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
                    escolha = next((i for i,b in enumerate(botoes) if b.collidepoint(evento.pos)), None)
                if escolha is not None:
                    simulacao = criar_simulacao(escolha, **condicoes)
                    if simulacao is None:
                        _, tipo, ajuda = FICHEIROS_GENOMA[MODOS[escolha]]
                        mensagem = f'Modelo {tipo} {ajuda} ajuda indisponível. Verifica a pasta indicada em --pasta-modelos.'
                    else:
                        estado, acumulador, mensagem = 'SIMULACAO', 0.0, ''
            elif evento.type == pygame.KEYDOWN:
                tecla = evento.key
                if tecla == pygame.K_ESCAPE:
                    executando = False
                elif tecla == pygame.K_m:
                    estado, simulacao = 'MENU', None
                elif tecla in (pygame.K_r, pygame.K_c, pygame.K_o, pygame.K_n, pygame.K_a, pygame.K_b):
                    novas = dict(condicoes)
                    if tecla == pygame.K_c:
                        novas['cenario'] = CENARIOS[(CENARIOS.index(novas['cenario'])+1)%len(CENARIOS)]
                    elif tecla == pygame.K_o:
                        novas['perfil_obstaculos'] = PERFIS_OBSTACULOS[(PERFIS_OBSTACULOS.index(novas['perfil_obstaculos'])+1)%len(PERFIS_OBSTACULOS)]
                    elif tecla == pygame.K_n:
                        novas['semente'] += 1
                    elif tecla == pygame.K_a:
                        atual = TAMANHOS.index(novas['num_agentes']) if novas['num_agentes'] in TAMANHOS else -1
                        novas['num_agentes'] = TAMANHOS[(atual+1)%len(TAMANHOS)]
                    elif tecla == pygame.K_b:
                        atual = next(i for i,p in enumerate(PERFIS_SENSORES) if p[1:] == (novas['ruido'],novas['falha']))
                        _,novas['ruido'],novas['falha'] = PERFIS_SENSORES[(atual+1)%len(PERFIS_SENSORES)]
                    novo = criar_simulacao(MODOS.index(simulacao.modo), **novas)
                    if novo is not None:
                        for nome in ('mostrar_painel','mostrar_feromonas','tipo_feromona','mostrar_sensores','velocidade_simulacao'):
                            setattr(novo,nome,getattr(simulacao,nome))
                        simulacao, condicoes, acumulador = novo, novas, 0.0
                elif tecla == pygame.K_SPACE:
                    simulacao.em_pausa = not simulacao.em_pausa
                elif tecla in (pygame.K_h,pygame.K_f,pygame.K_s):
                    campo = {pygame.K_h:'mostrar_painel',pygame.K_f:'mostrar_feromonas',pygame.K_s:'mostrar_sensores'}[tecla]
                    setattr(simulacao,campo,not getattr(simulacao,campo))
                elif tecla == pygame.K_t:
                    tipos = ('ambas','comida','casa')
                    simulacao.tipo_feromona = tipos[(tipos.index(simulacao.tipo_feromona)+1)%len(PERFIS_OBSTACULOS)]
                elif tecla == pygame.K_p:
                    velocidades = (1,2,4,8)
                    simulacao.velocidade_simulacao = velocidades[(velocidades.index(simulacao.velocidade_simulacao)+1)%4]
        if estado == 'MENU':
            ecra.fill((18,24,34))
            for i,botao in enumerate(botoes):
                modo = MODOS[i]
                ativo = modo not in FICHEIROS_GENOMA or FICHEIROS_GENOMA[modo][0].exists()
                pygame.draw.rect(ecra,(35,110,100) if ativo else (55,58,65),botao,border_radius=9)
                img = fonte.render(f'{i+1}. {NOMES_MODOS[i]}',True,(237,240,246))
                ecra.blit(img,img.get_rect(center=botao.center))
            linhas = ['1–8: selecionar | sem ajuda = seis entradas temporais ocultas',
                      'Durante a simulação: C cenário | O obstáculos | N nova semente',
                      'A agentes (18/10/50/200) | B ruído/falhas | R repetir condições',
                      'Mudar condições reinicia o ensaio. M volta ao menu.', mensagem]
            for i,linha in enumerate(linhas):
                img = pequena.render(linha,True,(237,240,246))
                ecra.blit(img,img.get_rect(center=(LARGURA//2,555+i*27)))
        else:
            if not (simulacao.em_pausa or simulacao.terminada):
                acumulador += delta*simulacao.velocidade_simulacao
                while acumulador >= PASSO_SIMULACAO and not simulacao.terminada:
                    simulacao.atualizar(PASSO_SIMULACAO)
                    acumulador -= PASSO_SIMULACAO
            desenhar(ecra,simulacao,fonte,pequena)
            if simulacao.terminada:
                desenhar_resultado(ecra,simulacao)
        pygame.display.flip()
    pygame.quit()
