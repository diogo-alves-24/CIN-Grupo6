# Forrageamento espacial | Grupo 6

Projeto de Computação Inspirada na Natureza. O simulador compara o passeio aleatório, a coordenação por feromonas e três redes neuronais (MLP, NEAT e NEAT Rec), cada uma com e sem ajuda temporal. A missão consiste em entregar 36 recursos no ninho.

## Preparação em macOS ou Linux

Abre o terminal na pasta que contém este README. Usa de preferência a mesma versão de Python 3.12 em todos os computadores. A versão de referência para o Docker é 3.12.10.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
~~~

Se reabrires o terminal, repete os comandos `source` e `export`.

O simulador também permite usar as duas estratégias manuais antes de treinar.

~~~sh
python main.py --agentes 18
~~~

## Protocolo completo

~~~sh
python treinar_todas.py --geracoes 50 --populacao 50 --duracao 200 --processos 4 --sementes 101 102 103 104 --semente-evolucao 2026 --pasta-saida modelos
python avaliar.py --pasta-modelos modelos --duracao 300 --processos 4 --saida resultados
open resultados/tabela.html
~~~

O comando `open` abre a tabela no macOS. Em Linux, usa `xdg-open resultados/tabela.html`.

O treino das seis variantes é sequencial. Cada genoma é avaliado com 18 agentes, sensores sem perturbações e o perfil original de obstáculos. As sementes 101 a 104 correspondem aos cenários agrupado, disperso, distante e próximo. Os obstáculos ficam parados e o cenário próximo não inclui obstáculos. As colisões entre agentes mantêm-se ativas.

Com os comandos acima são **4 episódios por genoma**, 10 000 por variante e 60 000 no lote. A pontuação de treino combina 80% da média dos quatro episódios com 20% da pior pontuação. Acompanha o progresso em `modelos/logs` e `modelos/manifesto_treino.json`.

Se já treinaste com obstáculos móveis, guarda esse lote separadamente. Para avaliar o movimento como uma condição inédita, treina de novo numa pasta vazia.

A avaliação usa por omissão as sementes 9001 a 9020, sem sobreposição com o treino, e as seis redes congeladas mais Aleatório e Feromonas. Cada uma das 12 condições recebe o mesmo peso na média global. São 240 episódios por controlador e 1 920 no total. O passo é 0,05 s.

| Grupo | Condições |
|---|---|
| Referência | 18 agentes, obstáculos originais |
| Escala | 10, 50 ou 200 agentes, 36 recursos |
| Geometria fixa | 18 agentes, obstáculos deslocados ou densos |
| Movimento | 18 agentes, obstáculos móveis, sem ruído nem falhas |
| Sensores | 18 agentes, perfil original, ruído de 10% ou 20%, falhas de 10% ou 30%, separadamente |
| Combinada | 18 agentes, perfil original, ruído de 10% e falhas de 10% |

Só a condição de movimento usa obstáculos móveis. Para isolar o efeito do movimento, compara-a com a condição de obstáculos deslocados. Ambas começam com a mesma geometria e os mesmos recursos.

O primeiro e o segundo comandos recusam sobrescrever um lote ou resultados existentes. Para uma repetição independente, escolhe pastas novas. Se mudares a pasta de treino, passa-a também em --pasta-modelos na avaliação e na interface. Para treinar uma única variante, usa, por exemplo, `python treinar.py --rede mlp --ajuda com --geracoes 50 --populacao 50 --duracao 200 --processos 4 --pasta-saida lote_mlp`.

## Ler as métricas

- resultados/tabela.html contém as médias por condição e globais. resultados/relatorio.html acrescenta gráficos de desempenho, custos e contactos.
- resultados/resultados.json e simulacoes.csv contêm os ensaios individuais. resultados_benchmark.json só inclui a referência. resumo.csv contém médias e intervalos. Em comparacoes.csv filtra tipo=movimento para medir o efeito de pôr em movimento os obstáculos do perfil deslocado, com o mesmo mapa de partida. O delta é móvel menos fixo.
- colisoes mede contactos com obstáculos. bordas regista contactos com a arena. colisoes_agentes conta cada par em choque uma vez por sequência de passos consecutivos. colisoes_por_agente é o número médio de participações em choques (duas por par, dividido por N). percurso_obstaculos é a soma das distâncias que os obstáculos percorreram em píxeis.
- A aptidão anterior recebe uma penalização adicional de 35 vezes min(1, choques entre agentes / (N × max(1, T/30))), com T em segundos. A soma dos pesos secundários absolutos passa a 990, abaixo dos 1 000 pontos de uma entrega. O peso 35 é uma escolha experimental. Verifica pares_norm para identificar saturação.

## Física e demonstração

Os agentes são discos de raio 7. A colocação hexagonal começa no centro e estende-se para fora do ninho nas equipas grandes. Apenas os exploradores que passaram pelo ninho podem iniciar um trilho de casa. A posição inicial afeta o tempo até aos primeiros recursos e a cobertura inicial. A ordem de atualização é rotativa. A grelha espacial só serve à física.

Uma trajetória que atingiria outro agente é cancelada antes de se calcular energia, recolha ou depósito. O agente que tentou avançar roda 90 graus. O choque é uma resposta física discreta, sem conservação de momento. O agente não recebe posições globais dos vizinhos. Os obstáculos móveis avançam a 24 px/s, invertem o sentido perante limites, ninho, posições dos recursos, outros obstáculos ou agentes. A trajetória pode por isso divergir entre controladores. O traço laranja indica a direção do movimento.

~~~sh
python main.py --pasta-modelos modelos --semente 9001 --cenario agrupado --obstaculos moveis --agentes 18
python main.py --pasta-modelos modelos --obstaculos original --agentes 18 --semente 9001 --cenario agrupado --sensores combinado
~~~

O alterna o perfil de obstáculos, A alterna a dimensão, B alterna as perturbações sensoriais, R reinicia, F mostra ou oculta feromonas, H oculta o painel e Espaço pausa. Para o artigo, guarda a captura da arena como foto.png. O painel de avaliação é gerado automaticamente no fim da avaliação.

## Reprodução entre computadores

Para isolar o efeito da plataforma, copia o mesmo lote modelos para os dois computadores e avalia com as mesmas sementes. Compara os dois JSON completos, por exemplo com uma repetição num só processo.

~~~sh
python avaliar.py --pasta-modelos modelos --processos 1 --saida repeticao
python comparar_execucoes.py resultados/resultados.json repeticao/resultados.json
~~~

O comparador usa modo, condição e semente, ignora os tempos reais e de CPU, verifica as restantes métricas e avisa sobre alterações de código, ambiente e ficheiros. Por omissão exige igualdade exata. Com --tolerancia 1e-8 aceita essa diferença absoluta em valores de vírgula flutuante. Uma divergência nas trajetórias pode resultar de diferenças numéricas pequenas entre plataformas. A repetição exata não é garantida. Para estimar a variabilidade da evolução, repete separadamente o treino com outra --semente-evolucao e outra pasta.

### Ambiente Docker opcional para treino e avaliação sem janela

No diretório do projeto, para uniformizar o ambiente entre membros do grupo, incluindo a arquitetura da imagem, podes usar os comandos seguintes. Usar a mesma imagem guardada é preferível a reconstruí-la em cada máquina. A emulação amd64 pode ser lenta em Macs com Apple Silicon.

~~~sh
docker build --platform linux/amd64 -t cin-grupo6 .
mkdir -p dados
docker run --rm --platform linux/amd64 -v "$PWD/dados:/dados" cin-grupo6 python treinar_todas.py --geracoes 50 --populacao 50 --duracao 200 --processos 4 --pasta-saida /dados/modelos
docker run --rm --platform linux/amd64 -v "$PWD/dados:/dados" cin-grupo6 python avaliar.py --pasta-modelos /dados/modelos --processos 4 --saida /dados/resultados
~~~

Neste caso, os ficheiros ficam dentro de dados. Na interface local indica --pasta-modelos dados/modelos.
