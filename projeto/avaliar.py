"""Avaliação de Random Walk, feromonas, NEAT manual, NEAT recorrente e MLP.

python avaliar.py                           # três redes, 20 sementes, 300 s
python avaliar.py --redes neat neat_recorrente # comparar os dois NEAT
python avaliar.py --testes desempenho       # apenas benchmark nominal
python avaliar.py --testes robustez         # nominal + ruído e falhas
python avaliar.py --testes desempenho --ruido 0.1 --saida resultados/teste_ruido

Os modelos ficam congelados. A saída inclui JSON, CSV, gráficos e HTML. --ajudas com sem compara as duas
variantes de cada rede. --pasta-modelos aceita a saída de treinar_todas.py.
O benchmark nominal também é exportado no formato anterior para ablações.
"""
import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import argparse
import csv
import hashlib
import html
import json
import multiprocessing as mp
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from simulacao.protocolo import ambiente, codigo
from simulacao.experiencias import PERFIS_OBSTACULOS
from simulacao.avaliacao import simular, VERSAO_AVALIACAO
from simulacao.rede_neuronal import (carregar_genoma, adicionar_argumentos_modelos,
                                     caminhos_modelos)
from simulacao.config_neat import TIPOS_REDE, VERSAO_MOTOR
from simulacao.controladores import MODO_POR_VARIANTE
from simulacao.caminhos import RESULTADOS, caminho_registado, nova_pasta
from tabela import gerar_tabela
from simulacao.variantes import AJUDAS, VERSAO_ABLACAO

PASTA = Path(__file__).resolve().parent
METRICAS = ('fitness', 'entregues', 't50', 't100', 't_transp', 't_transp_entregues',
            'rapidez_transporte', 'conclusao_rapida',
            'progresso_regresso', 'cobertura',
            'energia', 'colisoes', 'colisoes_agentes', 'colisoes_por_agente', 'bordas', 'tempo_bloqueado', 'bloqueios', 'concluiu')
# Quanto menor melhor:
MENOR_MELHOR = {'t50', 't100', 't_transp', 't_transp_entregues', 'bordas', 'energia', 'colisoes', 'colisoes_agentes', 'colisoes_por_agente', 'tempo_bloqueado', 'bloqueios', 'tempo_cpu', 'tempo_real',
                'energia_por_agente', 'energia_por_entrega', 'cpu_por_segundo_simulado', 't100_sucesso'}


def _tarefa(args):
    modo, semente, duracao, passo, genoma, cenario, condicoes = args
    return modo, semente, simular(modo, semente, duracao, passo, genoma, cenario, **condicoes)


def bootstrap_ic(diferencas, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diferencas, float)
    medias = rng.choice(d, size=(n, d.size), replace=True).mean(axis=1)
    return np.percentile(medias, [2.5, 97.5])


METRICAS_ESTUDO = (*METRICAS, 'percurso_obstaculos', 'pares_norm', 'tempo_simulado', 'tempo_real', 'tempo_cpu',
                   'energia_por_agente', 'energia_por_entrega', 'entregas_por_agente',
                   'entregas_por_segundo', 'cpu_por_segundo_simulado',
                   'taxa_recolha', 'entregas_por_segundo_limite', 't100_sucesso')


def criar_condicoes(testes):
    base = dict(nome='nominal', familia='desempenho', num_agentes=18,
                perfil_obstaculos='original', ruido=0.0, falha=0.0)
    condicoes = [base]
    if 'escalabilidade' in testes:
        condicoes += [dict(base, nome=f'agentes_{n}', familia='escalabilidade', num_agentes=n)
                      for n in (10,50,200)]
    if 'obstaculos' in testes:
        condicoes += [dict(base, nome=f'obstaculos_{p}', familia='obstaculos', perfil_obstaculos=p)
                      for p in ('deslocados','densos','moveis')]
    if 'robustez' in testes:
        condicoes += [dict(base, nome=f'ruido_{int(r*100)}', familia='robustez', ruido=r) for r in (.1,.2)]
        condicoes += [dict(base, nome=f'falhas_{int(f*100)}', familia='robustez', falha=f) for f in (.1,.3)]
    if 'combinado' in testes:
        condicoes.append(dict(base, nome='combinado', familia='combinado',
                              ruido=.10, falha=.10))
    return condicoes


def executar_tarefa(tarefa):
    modo, genoma, semente, condicao, duracao, passo, cenario = tarefa
    opcoes = {k:condicao[k] for k in ('num_agentes','perfil_obstaculos','ruido','falha')}
    inicio, cpu = time.perf_counter(), time.process_time()
    resultado = simular(modo,semente,duracao,passo,genoma,cenario,**opcoes)
    resultado['tempo_cpu'] = time.process_time()-cpu
    resultado['tempo_real'] = time.perf_counter()-inicio
    n, e, t = opcoes['num_agentes'], resultado['entregues'], resultado['tempo_simulado']
    resultado.update(energia_por_agente=resultado['energia']/n,
                     energia_por_entrega=resultado['energia']/e if e else None,
                     entregas_por_agente=e/n, entregas_por_segundo=e/t if t else 0.0,
                     cpu_por_segundo_simulado=resultado['tempo_cpu']/t if t else None)
    # Ausência de entregas não é um transporte de duração zero.
    if not e:
        resultado['t_transp_entregues'] = None
    resultado.update(taxa_recolha=e/resultado['num_recursos'],
                     entregas_por_segundo_limite=e/duracao,
                     t100_sucesso=resultado['t100'] if resultado['concluiu'] else None)
    return dict(modo=modo,semente=semente,condicao=condicao['nome'],**resultado)


def intervalo(valores):
    if len(valores)<2:
        return [None,None]
    return [float(x) for x in bootstrap_ic(valores)]


def resumir(registos):
    resumo=[]
    for condicao,modo in sorted({(r['condicao'],r['modo']) for r in registos}):
        linhas=[r for r in registos if r['condicao']==condicao and r['modo']==modo]
        for metrica in METRICAS_ESTUDO:
            valores=[r[metrica] for r in linhas if r.get(metrica) is not None]
            resumo.append(dict(condicao=condicao,modo=modo,metrica=metrica,n=len(valores),
                media=float(np.mean(valores)) if valores else None,
                desvio=float(np.std(valores,ddof=1)) if len(valores)>1 else None,
                ic95=intervalo(valores)))
    return resumo


def comparar(registos):
    indice={(r['condicao'],r['modo'],r['semente']):r for r in registos}
    condicoes=sorted({r['condicao'] for r in registos})
    modos=sorted({r['modo'] for r in registos})
    sementes=sorted({r['semente'] for r in registos})
    pares=[]
    for c in condicoes:
        candidatos=[]
        for ajuda in AJUDAS:
            ff = MODO_POR_VARIANTE['neat', ajuda]
            rec = MODO_POR_VARIANTE['neat_recorrente', ajuda]
            mlp = MODO_POR_VARIANTE['mlp', ajuda]
            candidatos += [(m, base) for m in (ff, rec, mlp)
                           for base in ('Aleatório', 'RW + Feromonas')]
            candidatos += [(rec, ff), (rec, mlp), (ff, mlp)]
        for candidato, referencia in candidatos:
            if candidato in modos and referencia in modos:
                pares.append(('controladores',c,candidato,c,referencia))
        for tipo in TIPOS_REDE:
            sem, com = MODO_POR_VARIANTE[tipo, 'sem'], MODO_POR_VARIANTE[tipo, 'com']
            if sem in modos and com in modos:
                pares.append(('ajuda_temporal',c,sem,c,com))
        if c!='nominal':
            pares += [('condicoes',c,m,'nominal',m) for m in modos ]
    if {'obstaculos_deslocados','obstaculos_moveis'} <= set(condicoes):
        pares += [('movimento','obstaculos_moveis',m,'obstaculos_deslocados',m) for m in modos]
    comparacoes=[]
    for tipo,c1,m1,c0,m0 in pares:
        for metrica in METRICAS_ESTUDO:
            dados=[(indice[(c1,m1,s)].get(metrica),indice[(c0,m0,s)].get(metrica)) for s in sementes
                   if (c1,m1,s) in indice and (c0,m0,s) in indice]
            dados=[(a,b) for a,b in dados if a is not None and b is not None]
            if not dados:
                continue
            diferencas=[a-b for a,b in dados]
            referencia=float(np.mean([b for a,b in dados]))
            delta=float(np.mean(diferencas))
            comparacoes.append(dict(tipo=tipo,condicao=c1,modo=m1,referencia_condicao=c0,
                referencia_modo=m0,metrica=metrica,n=len(dados),delta=delta,
                delta_percentual=100*delta/referencia if abs(referencia)>1e-9 else None,
                ic95=intervalo(diferencas)))
    return comparacoes


def escrever_csv(caminho, linhas):
    if not linhas:
        return
    with caminho.open('w',newline='',encoding='utf-8-sig') as f:
        campos=list(linhas[0])
        escritor=csv.DictWriter(f,fieldnames=campos)
        escritor.writeheader(); escritor.writerows(linhas)


def gerar_relatorio(pasta,dados):
    # Importação tardia: os processos de simulação não carregam matplotlib.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    resumo=dados['resumo']
    condicoes=[c['nome'] for c in dados['condicoes']]
    modos=dados['modos']
    indice={(r['condicao'],r['modo'],r['metrica']):r for r in resumo}
    for nome,metricas in [('desempenho',['entregues','concluiu','t100','energia']),
                          ('contactos',['colisoes','colisoes_agentes','colisoes_por_agente','bordas']),
                          ('eficiencia',['energia_por_entrega','energia_por_agente','tempo_cpu','cpu_por_segundo_simulado'])]:
        figura,eixos=plt.subplots(2,2,figsize=(15,9),constrained_layout=True)
        for eixo,metrica in zip(eixos.flat,metricas):
            x=np.arange(len(condicoes)); largura=.8/len(modos)
            for i,modo in enumerate(modos):
                valores=[indice[(c,modo,metrica)]['media'] for c in condicoes]
                barras=eixo.bar(x+(i-(len(modos)-1)/2)*largura,
                               [np.nan if v is None else v for v in valores],largura,label=modo)
                for barra,c,v in zip(barras,condicoes,valores):
                    lo,hi=indice[(c,modo,metrica)]['ic95']
                    if v is not None and lo is not None:
                        eixo.errorbar(barra.get_x()+largura/2,v,yerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='none',ecolor='black',capsize=2,lw=.7)
            eixo.set_title(metrica); eixo.set_xticks(x,condicoes,rotation=40,ha='right')
            eixo.grid(axis='y',alpha=.2)
        eixos.flat[0].legend(fontsize=8)
        figura.suptitle('Avaliação — médias e IC95% entre sementes')
        figura.savefig(pasta/f'{nome}.png',dpi=160); plt.close(figura)
    linhas=[]
    for c in condicoes:
        for m in modos:
            valores=[indice[(c,m,k)]['media'] for k in ('entregues','concluiu','t100','energia','tempo_cpu')]
            linhas.append('<tr><td>'+html.escape(c)+'</td><td>'+html.escape(m)+'</td>'+''.join(f'<td>{v:.3f}</td>' if v is not None else '<td>n/d</td>' for v in valores)+'</tr>')
    texto='''<!doctype html><html lang="pt"><meta charset="utf-8"><title>Avaliação</title>
<style>body{font:16px system-ui;max-width:1200px;margin:35px auto;padding:20px;color:#172331}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{width:100%}code{background:#eef2f5}</style>
<h1>Avaliação com e sem ajuda temporal</h1>
<p>Os modos sem sufixo são os modelos com ajuda. Nos modos "sem ajuda", seis
indicadores temporais são ocultados nas entradas da rede desde o treino.
As feromonas, regras base, sensores instantâneos e indicação de carga mantêm-se.</p>
<p>Modelos congelados. Na avaliação padrão, só a condição de obstáculos móveis tem movimento. A condição combinada usa 18 agentes, o perfil original, 10% de ruído e 10% de falhas. Referência nominal
(por defeito: 18 agentes, obstáculos originais, sensores normais).
Os parâmetros efetivos estão no JSON. Consulte os avisos sobre as sementes de treino.</p>
<p>Recursos mantidos em 36 para a escala: estuda-se uma carga de trabalho fixa.
As colisões entre agentes são contadas por par, separadamente dos obstáculos. Tempos CPU/reais dependem do computador e da
concorrência; use um processo para comparar custo computacional com menos interferência.</p>
<p>t100 inclui o limite nas execuções incompletas: ler com a conclusão. Energia por
entrega é indefinida quando não há entregas; esses casos não entram nessa média
(consulte n no resumo). IC95% são descritivos, sem correção para comparações múltiplas.
Uma semente não permite estimar IC. Os perfis deslocado e móvel começam com os mesmos obstáculos. No segundo, os obstáculos deslocam-se durante a missão. A rede recorrente
conserva apenas ativações privadas por agente durante o episódio, com pesos fixos.</p>'''
    texto+='<p>Configuração e modelos: <a href="resultados.json">JSON completo</a>. '
    texto+='<a href="simulacoes.csv">Simulações</a> | <a href="resumo.csv">Resumo</a> | <a href="comparacoes.csv">Diferenças emparelhadas</a>.</p>'
    texto+='<p>Modelos ausentes: '+html.escape(', '.join(dados['modelos_ausentes']) or 'nenhum')+'</p>'
    texto+='<ul>'+''.join('<li>'+html.escape(aviso)+'</li>' for aviso in dados.get('avisos',[]))+'</ul>'
    texto+='<img src="desempenho.png" alt="Desempenho"><img src="eficiencia.png" alt="Eficiência"><img src="contactos.png" alt="Contactos">'
    texto+='<table><tr><th>Condição</th><th>Modo</th><th>Entregas</th><th>Conclusão (0–1)</th><th>t100 (s)</th><th>Energia</th><th>CPU (s)</th></tr>'+''.join(linhas)+'</table></html>'
    (pasta/'relatorio.html').write_text(texto,encoding='utf-8')



def exportar_benchmark(caminho, dados):
    """Preserva o formato modo -> semente -> métricas usado pelas ablações."""
    resultados = {modo: {} for modo in dados['modos']}
    for registo in dados['simulacoes']:
        if registo['condicao'] == 'nominal':
            resultados[registo['modo']][str(registo['semente'])] = {
                k: v for k, v in registo.items()
                if k not in ('modo', 'semente', 'condicao')}
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(resultados, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    referencia = next(c for c in dados['condicoes'] if c['nome'] == 'nominal')
    metadados = {k: dados[k] for k in ('versao_avaliacao', 'modo_fuga', 'sementes', 'duracao', 'passo', 'cenario')}
    metadados['ajudas'] = dados.get('ajudas', ['com'])
    metadados['versao_ablacao'] = dados.get('versao_ablacao', VERSAO_ABLACAO)
    metadados['condicoes'] = {k: referencia[k] for k in ('num_agentes', 'perfil_obstaculos', 'ruido', 'falha')}
    caminho.with_suffix('.meta.json').write_text(json.dumps(metadados, indent=2), encoding='utf-8')
    print(f'Benchmark de referência: {caminho.resolve()}', flush=True)


def mostrar_resultados(dados):
    """Mostra arquitetura e ablação; todas as diferenças são candidato - referência."""
    indice = {(r['condicao'], r['modo'], r['metrica']): r['media'] for r in dados['resumo']}
    print(f"\nRESUMO | {len(dados['sementes'])} sementes | limite {dados['duracao']:g} s")
    print('Modos neuronais sem o sufixo "sem ajuda" usam os seis indicadores temporais.')
    for condicao in dados['condicoes']:
        nome = condicao['nome']
        print(f"\n{nome} | {condicao['num_agentes']} agentes")
        print(f"{'Controlador':<34}{'Entregas':>10}{'Conclusão':>12}{'t100 (s)':>12}{'Energia':>12}")
        for modo in dados['modos']:
            e, c, t, energia = [indice[nome, modo, k] for k in ('entregues', 'concluiu', 't100', 'energia')]
            print(f'{modo:<34}{e:>10.2f}{100*c:>11.1f}%{t:>12.2f}{energia:>12.1f}')
        pares=[]
        for ajuda in AJUDAS:
            pares.append((f'Recorrente - feedforward ({ajuda} ajuda)',
                          MODO_POR_VARIANTE['neat_recorrente', ajuda], MODO_POR_VARIANTE['neat', ajuda]))
        for tipo in TIPOS_REDE:
            pares.append((f'{tipo}: sem - com ajuda', MODO_POR_VARIANTE[tipo, 'sem'],
                          MODO_POR_VARIANTE[tipo, 'com']))
        for titulo, candidato, referencia in pares:
            if candidato not in dados['modos'] or referencia not in dados['modos']:
                continue
            dif = [indice[nome, candidato, k] - indice[nome, referencia, k]
                   for k in ('entregues', 't100', 'energia')]
            print(f'{titulo}: entregas {dif[0]:+.2f}, tempo {dif[1]:+.2f} s, energia {dif[2]:+.1f}')
    print('\nTempo inclui o limite nas execuções incompletas: ler com a conclusão.')
    print('IC95% emparelhados e restantes métricas nos CSV/JSON.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--testes',nargs='+',choices=('desempenho','obstaculos','escalabilidade','robustez','combinado'),default=['desempenho','obstaculos','escalabilidade','robustez','combinado'])
    p.add_argument('--sementes',type=int,nargs='+',default=list(range(9001,9021)))
    p.add_argument('--duracao',type=float,default=300)
    p.add_argument('--passo',type=float,default=.05)
    p.add_argument('--cenario',choices=('variado','proximo','agrupado','disperso','distante'),default='variado')
    p.add_argument('--processos',type=int,default=4)
    adicionar_argumentos_modelos(p)
    p.add_argument('--ajudas',nargs='+',choices=AJUDAS,default=list(AJUDAS),
                   help='Variantes a comparar: com, sem ou com sem ajuda temporal.')
    p.add_argument('--redes',nargs='+',choices=TIPOS_REDE,default=list(TIPOS_REDE),
                   help='Redes a avaliar; inclui sempre Random Walk e RW + Feromonas.')
    p.add_argument('--permitir-modelos-em-falta',action='store_true')
    p.add_argument('--saida', type=Path,
                   help='Pasta de saída. Por omissão cria resultados/avaliacao_DATA_HORA.')
    p.add_argument('--agentes',type=int,default=18)
    p.add_argument('--obstaculos',choices=PERFIS_OBSTACULOS,default='original')
    p.add_argument('--ruido',type=float,default=0.0)
    p.add_argument('--falha',type=float,default=0.0)
    p.add_argument('--gerar-tabela', '--gerar-painel', dest='gerar_tabela', type=Path,
                   help='Cria tabela.html junto de um resultados.json, sem simular.')
    p.add_argument('--mostrar-resultados',type=Path,help='Mostra um resultados.json existente sem repetir as simulações.')
    a=p.parse_args()
    if a.gerar_tabela is not None:
        try:
            dados = json.loads(a.gerar_tabela.read_text(encoding='utf-8'))
            print(gerar_tabela(dados, a.gerar_tabela.parent / 'tabela.html'))
        except (OSError, ValueError, KeyError, TypeError) as erro:
            p.error(f'Não foi possível gerar a tabela. {erro}')
        return
    if a.mostrar_resultados is not None:
        try:
            dados = json.loads(a.mostrar_resultados.read_text(encoding='utf-8'))
            if not isinstance(dados, dict) or not all(k in dados for k in ('modos', 'resumo', 'condicoes', 'sementes', 'duracao')):
                p.error('Usa o resultados.json do estudo completo, não o resultados_benchmark.json.')
            mostrar_resultados(dados)
        except (OSError, ValueError, KeyError, TypeError) as erro:
            p.error(f'Não foi possível ler os resultados: {erro}')
        return
    if a.agentes < 1 or not 0 <= a.ruido <= 1 or not 0 <= a.falha <= 1:
        p.error('Agentes >= 1; ruído e falha entre 0 e 1.')
    personalizada = (a.agentes != 18 or a.obstaculos != 'original' or a.ruido != 0 or a.falha != 0)
    if personalizada and set(a.testes) != {'desempenho'}:
        p.error('Para uma condição personalizada usa --testes desempenho. A bateria completa usa a referência nominal.')
    if a.saida is None:
        a.saida = nova_pasta(RESULTADOS, 'avaliacao')
    # Uma saída .json mantém a exportação anterior; o estudo fica numa pasta irmã.
    ficheiro_benchmark = a.saida if a.saida.suffix.lower() == '.json' else a.saida/'resultados_benchmark.json'
    if a.saida.suffix.lower() == '.json':
        a.saida = a.saida.with_name(a.saida.stem + '_estudo')
    if (a.saida / 'resultados.json').exists() or (a.saida / 'parciais.jsonl').exists() or ficheiro_benchmark.exists():
        p.error('Já existem resultados neste destino. Indica outra --saida ou omite a opção.')
    if not np.isfinite(a.duracao) or not np.isfinite(a.passo) or a.duracao<=0 or a.passo<=0 or a.processos<1:
        p.error('Duração/passo positivos e processos >= 1.')
    if a.passo > .05:
        p.error('O passo de avaliação deve ser no máximo 0,05 s.')
    sementes=list(dict.fromkeys(a.sementes))
    modelos={'Aleatório':None,'RW + Feromonas':None}; fontes={}; ausentes=[]; avisos=[]
    caminhos = caminhos_modelos(a)
    variantes = [(tipo, ajuda) for ajuda in dict.fromkeys(a.ajudas)
                 for tipo in dict.fromkeys(a.redes)]
    for tipo, ajuda in variantes:
        modo, ficheiro = MODO_POR_VARIANTE[tipo, ajuda], caminhos[tipo, ajuda]
        if not ficheiro.exists():
            ausentes.append(modo)
            if not a.permitir_modelos_em_falta:
                p.error(f'Falta {ficheiro}. Treina o modelo ou usa --permitir-modelos-em-falta.')
            continue
        try: modelos[modo], metadados=carregar_genoma(ficheiro,tipo_esperado=tipo,devolver_metadados=True,ajuda_esperada=ajuda)
        except ValueError as erro: p.error(str(erro))
        fontes[modo]=dict(caminho=caminho_registado(ficheiro),sha256=hashlib.sha256(ficheiro.read_bytes()).hexdigest(),metadados=metadados)
        parametros=metadados.get('parametros',{})
        if metadados.get('importado_legado'):
            avisos.append(f'{modo}: modelo treinado pelo motor antigo, importado apenas para inferência.')
        if tipo == 'neat_recorrente' and parametros.get('passo') != a.passo:
            avisos.append(f'{modo}: o passo difere do treino (ou não está registado); altera a escala temporal da memória.')
        if not parametros:
            p.error(f'{modo}: falta o registo da versão de treino.')
        elif parametros.get('versao_avaliacao') != VERSAO_AVALIACAO:
            p.error(f'{modo}: física de treino anterior. Usa o lote treinado nesta versão.')
        if 'moveis' in parametros.get('perfis', []):
            avisos.append(f'{modo} foi treinado com obstáculos móveis. Para medir a generalização ao movimento, usa um novo lote com o perfil original.')
        sobrepostas=sorted(set(sementes)&set(parametros.get('sementes',[])))
        if sobrepostas:
            p.error(f'{modo}: sementes já usadas no treino: {sobrepostas}. Escolhe outras sementes para o teste.')
    # A identidade das ajudas é verificada no carregamento. Regista também
    # diferenças no orçamento, para evitar interpretar treinos distintos como
    # uma ablação controlada da mesma arquitetura.
    for tipo in TIPOS_REDE:
        com, sem = MODO_POR_VARIANTE[tipo, 'com'], MODO_POR_VARIANTE[tipo, 'sem']
        if com in fontes and sem in fontes:
            a_com = fontes[com]['metadados'].get('parametros', {})
            a_sem = fontes[sem]['metadados'].get('parametros', {})
            campos = ('geracoes', 'populacao', 'duracao', 'passo', 'sementes', 'semente_evolucao', 'perfis')
            diferentes = [k for k in campos if a_com.get(k) != a_sem.get(k)]
            if diferentes:
                avisos.append(f'{tipo}: com/sem ajuda têm parâmetros de treino diferentes: {diferentes}.')
    condicoes=criar_condicoes(a.testes)
    if personalizada:
        condicoes[0].update(num_agentes=a.agentes, perfil_obstaculos=a.obstaculos,
                            ruido=a.ruido, falha=a.falha)
    tarefas=[(m,g,s,c,a.duracao,a.passo,a.cenario) for c in condicoes for m,g in modelos.items() for s in sementes]
    a.saida.mkdir(parents=True,exist_ok=True)
    print(f'{len(condicoes)} condições × {len(modelos)} modos × {len(sementes)} sementes = {len(tarefas)} simulações.',flush=True)
    if ausentes: print('AVISO: modelos ausentes: '+', '.join(ausentes),flush=True)
    for aviso in avisos: print('AVISO: '+aviso,flush=True)
    # Regista a implementação efetiva: estudos antigos podem partilhar a
    # mesma versão declarada apesar de conterem alterações de comportamento.
    codigo_sha256 = codigo()
    registos=[]
    pool=mp.Pool(a.processos) if a.processos>1 else None
    inicio=time.perf_counter()
    try:
        resultados=pool.imap_unordered(executar_tarefa,tarefas,chunksize=1) if pool else map(executar_tarefa,tarefas)
        with (a.saida/'parciais.jsonl').open('w',encoding='utf-8') as f:
            for r in resultados:
                registos.append(r); f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
                if len(registos)%10==0 or len(registos)==len(tarefas):
                    print(f'{len(registos)}/{len(tarefas)} | {time.perf_counter()-inicio:.1f}s',flush=True)
    except BaseException:
        if pool: pool.terminate()
        raise
    finally:
        if pool: pool.close(); pool.join()
    registos.sort(key=lambda r:(r['condicao'],r['modo'],r['semente']))
    dados=dict(versao='avaliacao_fisica_v3',codigo_sha256=codigo_sha256,
        instante_utc=datetime.now(timezone.utc).isoformat(),
        num_recursos=registos[0]['num_recursos'],versao_ablacao=VERSAO_ABLACAO,
        ajudas=list(dict.fromkeys(a.ajudas)),motor_inferencia=VERSAO_MOTOR,versao_avaliacao=VERSAO_AVALIACAO,modo_fuga=False,
        sementes=sementes,duracao=a.duracao,passo=a.passo,cenario=a.cenario,processos=a.processos,
        condicoes=condicoes,modos=list(modelos),modelos=fontes,modelos_ausentes=ausentes,avisos=avisos,
        ambiente=ambiente(),
        simulacoes=registos,resumo=resumir(registos),comparacoes=comparar(registos))
    (a.saida/'resultados.json').write_text(json.dumps(dados,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    escrever_csv(a.saida/'simulacoes.csv',registos)
    escrever_csv(a.saida/'resumo.csv',dados['resumo'])
    escrever_csv(a.saida/'comparacoes.csv',dados['comparacoes'])
    exportar_benchmark(ficheiro_benchmark, dados)
    mostrar_resultados(dados)
    pagina = gerar_tabela(dados, a.saida / 'tabela.html')
    print(f'Tabela de comparação: {pagina.resolve()}')
    gerar_relatorio(a.saida,dados)
    print(f'Relatório: {(a.saida/"relatorio.html").resolve()}')


if __name__=='__main__':
    main()
