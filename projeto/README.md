# Forrageamento: redes com e sem ajuda temporal

Esta versão inclui seis controladores neuronais: NEAT feedforward, NEAT recorrente
e MLP, cada um com e sem os seis indicadores temporais calculados pelo código.
Inclui também os controladores Random Walk e RW + Feromonas.

**Não foram executados testes, treinos ou simulações para preparar esta entrega.**
O ZIP foi criado a partir da versão atual em Downloads, preservando os modelos
NEAT já treinados, os históricos, os resultados e os documentos recebidos.
Ainda não existem modelos treinados sem ajuda. Os resultados antigos não são
resultados das novas variantes.

## Instalar

Dentro da pasta `projeto`, com Python 3.10 ou superior:

```bash
python -m pip install -r requirements.txt
```

O motor NEAT e os executores são próprios; não precisam de neat-python.

## Treinar todas as redes durante a noite

Um comando treina as seis combinações, em sequência, com os mesmos parâmetros
comuns usados anteriormente:

```bash
python treinar_todas.py --geracoes 30 --populacao 50 --duracao 200 --processos 4 --pasta-saida experiencias/noite
```

No macOS, para impedir a suspensão por inatividade enquanto o comando corre:

```bash
caffeinate -i python treinar_todas.py --geracoes 30 --populacao 50 --duracao 200 --processos 4 --pasta-saida experiencias/noite
```

Manter o computador ligado à corrente e a tampa aberta. `caffeinate` não é uma
funcionalidade do projeto; é um comando do macOS. O treino continua a depender
de o computador estar ligado e o processo a correr.

Ordem predefinida:

1. NEAT feedforward com ajuda.
2. NEAT feedforward sem ajuda.
3. NEAT recorrente com ajuda.
4. NEAT recorrente sem ajuda.
5. MLP com ajuda.
6. MLP sem ajuda.

Cada treino começa do zero. Usa as sementes de ambiente 101, 102, 103 e 104 e a
semente evolutiva 2026. São 6 000 episódios por treino e 36 000 no lote completo.
Os quatro processos pertencem ao treino corrente; não se lançam seis treinos
em paralelo. A duração real depende da máquina e da evolução dos controladores.
Não se executa o benchmark nem se abre a visualização no fim.

Parâmetros comuns: gerações, população, duração de cada episódio, sementes de
ambiente, semente evolutiva, passo de simulação, fitness e número de processos.
As configurações estruturais continuam específicas de cada arquitetura: a MLP
não sofre mutações de topologia; a recorrente permite ciclos. A mesma arquitetura
usa a mesma configuração genética com e sem ajuda.

A pasta pedida deve ser nova ou vazia. O programa recusa substituir resultados
já existentes. Para uma segunda noite, escolher outra pasta ou omitir
`--pasta-saida`: nesse caso é criada automaticamente uma pasta como
`experiencias/treino_todas_DATA_HORA`.

Cada variante produz modelo, histórico, configuração efetiva e um log. O ficheiro
`manifesto_treino.json` guarda os parâmetros comuns, comandos, estados, horários,
códigos de saída e nomes dos artefactos. As configurações de entrada são copiadas
para `configuracoes_iniciais`. Se forem alteradas entre treinos durante o lote,
o próximo treino que as utilize é recusado para não misturar parâmetros.

Por omissão, um erro interrompe o lote e conserva o que já terminou. Para tentar
as variantes seguintes mesmo quando uma falha, acrescentar `--continuar-em-erro`.
O programa devolve um código de erro no final se alguma execução falhou. Ctrl+C
interrompe o treino corrente e mantém os anteriores e os seus logs. Não existe
retoma automática do lote nem checkpoint da população; o melhor genoma guardado
não permite retomar a evolução no ponto exato onde foi interrompida.

Também se pode selecionar um subconjunto:

```bash
python treinar_todas.py --redes neat neat_recorrente --ajudas sem --pasta-saida experiencias/neat_sem_ajuda
```

Para repetir com outra inicialização evolutiva, mantendo essa inicialização
comum às variantes:

```bash
python treinar_todas.py --semente-evolucao 2027 --pasta-saida experiencias/noite_2027
```

## Avaliar as seis variantes após o treino

Comparação nominal nas mesmas 20 sementes de avaliação para todos os modelos:

```bash
python avaliar.py --ajudas com sem --pasta-modelos experiencias/noite --testes desempenho --duracao 300 --processos 4 --saida resultados_ablacao_temporal
```

São oito controladores (seis redes e duas referências manuais), portanto 160
simulações para o nominal. Para a bateria completa de dez condições, retirar
`--testes desempenho`: serão 1 600 simulações.

Para comparar apenas as duas arquiteturas NEAT com e sem ajuda:

```bash
python avaliar.py --redes neat neat_recorrente --ajudas com sem --pasta-modelos experiencias/noite --testes desempenho --saida resultados_neat_ajudas
```

O relatório HTML, JSON e CSV incluem:

- Cada rede contra os controladores manuais.
- Recorrente menos feedforward, separadamente com e sem ajuda.
- NEAT e recorrente contra MLP, dentro da mesma variante de ajuda.
- Sem ajuda menos com ajuda, para cada arquitetura (`tipo=ajuda_temporal` no CSV).
- Cada condição ambiental contra a nominal, para cada controlador neuronal.

Em `comparacoes.csv`, delta é sempre candidato menos referência. Para a ablação,
um delta positivo no tempo/energia significa que retirar as entradas aumentou
esses custos. Para entregas, um delta negativo significa que retirar as entradas
reduziu as entregas. As comparações são emparelhadas pela semente ambiental.

O avaliador usa apenas os modelos solicitados e assinala modelos em falta.
Não substitui silenciosamente um modelo sem ajuda por um modelo com ajuda.
As 20 sementes de avaliação continuam separadas das quatro de treino. Várias
sementes de ambiente não substituem a repetição do treino com outras sementes
evolutivas. O t100 inclui o limite nas execuções incompletas; ler com a conclusão.

## Visualizar

```bash
python main.py --pasta-modelos experiencias/noite
```

O menu tem duas referências manuais e duas colunas neuronais (com/sem ajuda).
As teclas 1–5 antigas mantêm-se; 6–8 selecionam as novas variantes:

| Tecla | Controlador |
|---|---|
| 1 | Random Walk |
| 2 | RW + Feromonas |
| 3 | NEAT feedforward com ajuda |
| 4 | MLP com ajuda |
| 5 | NEAT recorrente com ajuda |
| 6 | NEAT feedforward sem ajuda |
| 7 | MLP sem ajuda |
| 8 | NEAT recorrente sem ajuda |

C/O/N/A/B mudam cenário, obstáculos, semente, agentes e perturbação sensorial.
R repete, M regressa ao menu e P alterna a reprodução entre 1x/2x/4x/8x.
Uma nova simulação reinicia toda a memória recorrente, sem mudar os pesos.
Acelerar a reprodução mantém o passo físico de 0,05 s.

## Treinar individualmente

`--ajuda com` é o valor por omissão e mantém os comandos anteriores válidos.

```bash
python treinar.py --rede neat --ajuda com --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede neat --ajuda sem --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede neat_recorrente --ajuda com --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede neat_recorrente --ajuda sem --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede mlp --ajuda com --geracoes 30 --populacao 50 --duracao 200 --processos 4
python treinar.py --rede mlp --ajuda sem --geracoes 30 --populacao 50 --duracao 200 --processos 4
```

No treino individual, a pasta de saída predefinida é `projeto`. Repetir a mesma
variante nessa pasta substitui os seus ficheiros. Usar `--pasta-saida` para
preservar cada execução; o comando em lote já protege a pasta de saída.

## Nomes e carregamento dos modelos

| Arquitetura | Com ajuda | Sem ajuda |
|---|---|---|
| NEAT | `melhor_genoma_neat_manual.pkl` | `melhor_genoma_neat_manual_sem_ajuda.pkl` |
| NEAT recorrente | `melhor_genoma_neat_recorrente.pkl` | `melhor_genoma_neat_recorrente_sem_ajuda.pkl` |
| MLP | `melhor_genoma_mlp_manual.pkl` | `melhor_genoma_mlp_manual_sem_ajuda.pkl` |

Históricos e configurações usam os mesmos sufixos: por exemplo,
`historico_treino_neat_manual_sem_ajuda.json` e
`config_treino_neat_manual_sem_ajuda.ini`.

O modelo guarda a arquitetura e o perfil de ajuda. O carregador verifica que
coincidem com o modo solicitado. Modelos anteriores sem esse campo são tratados
como **com ajuda**, pois foram treinados com os seis sinais.

Os comandos `main.py` e `avaliar.py` aceitam `--pasta-modelos`, e caminhos
individuais podem substituir os nomes dentro dessa pasta:

| Variante | Opção de caminho |
|---|---|
| NEAT com ajuda | `--genoma` |
| Recorrente com ajuda | `--genoma-recorrente` |
| MLP com ajuda | `--genoma-mlp` |
| NEAT sem ajuda | `--genoma-sem-ajuda` |
| Recorrente sem ajuda | `--genoma-recorrente-sem-ajuda` |
| MLP sem ajuda | `--genoma-mlp-sem-ajuda` |

Por omissão, `avaliar.py` seleciona as três arquiteturas com ajuda. Para avaliar
os dois modelos que já estavam treinados no projeto recebido:

```bash
python avaliar.py --redes neat neat_recorrente --testes desempenho
```

A saída predefinida passa a `resultados_avaliacao_ajudas`, para preservar o estudo
anterior em `resultados_avaliacao_manual`.

## O que significa "sem ajuda"

As 28 posições de entrada são conservadas nas duas variantes. Nesta ablação,
seis posições são colocadas a zero imediatamente antes da inferência:

| Posição (a partir de 1) | Indicador ocultado |
|---|---|
| 19 | `progresso_local` |
| 20 | `tempo_sem_recursos` |
| 25 | `tempo_com_recurso` |
| 26 | `indice_ciclo` |
| 27 | `rotacao_recente` |
| 28 | `progresso_recente` |

A máscara é aplicada no executor neuronal e está ligada ao genoma. Atua no
treino, no benchmark e na visualização, tanto na MLP como nos dois NEAT.
Não se alteram os índices dos restantes sensores nem o número de genes de entrada.
As três posições antigas de fuga (13, 14 e 18) continuam a zero em ambas as variantes.
Assim, há 25 sinais potencialmente variáveis com ajuda e 19 sem ajuda.

Mantêm-se os sensores instantâneos, o estado de carga e a direção de referência
do controlador manual. A rede continua a produzir correções de direção e um
comando de velocidade sobre o RW + Feromonas. O genoma neutro continua a produzir
correções nulas nas duas variantes.

Os indicadores continuam a ser calculados pelo simulador para as métricas e as
regras que deles dependem. As regras de mudança de papel, os temporizadores de
depósito, a cinemática, a fitness e as feromonas não foram alterados. Existe
portanto memória no ambiente e no controlador base, e a direção de referência
pode refletir esse estado. Esta experiência deve ser descrita como **ablação
DOS INDICADORES TEMPORAIS EXPLÍCITOS nas entradas**, não como remoção de toda
a memória do sistema ou como controlador neuronal puro.

Na recorrente, o estado interno privado de cada agente continua ativo também
na variante sem ajuda. Todas as ligações entre nós internos/saídas usam o estado
do passo anterior; as ligações dos sensores usam a observação atual. Mantém-se
uma atualização por passo, sem aprendizagem de pesos durante o episódio.

## Código e documentação

- `simulacao/variantes.py`: perfil de ajuda e os seis índices mascarados.
- `simulacao/rede_neuronal.py`: aplicação da máscara, inferência e compatibilidade
  dos modelos, incluindo os modelos antigos.
- `simulacao/controladores.py`: nomes dos oito modos e controlador híbrido.
- `simulacao/config_neat.py`, `neat_manual.py`, `evolucao.py`: propagação e
  preservação do perfil de ajuda durante a evolução e o cruzamento.
- `treinar.py`: treino individual com `--ajuda`.
- `treinar_todas.py`: execução sequencial, logs e manifesto.
- `avaliar.py`: seleção das variantes e diferenças emparelhadas.
- `simulacao/aplicacao.py`: menu com os oito controladores.

O README da versão manual anterior está em `README_manual_anterior.md`; o README
ainda mais antigo está em `README_versao_anterior.md`. Servem como histórico.
Os PDFs e resultados anteriores não foram atualizados com conclusões sobre
variantes que ainda não foram treinadas nem avaliadas.
