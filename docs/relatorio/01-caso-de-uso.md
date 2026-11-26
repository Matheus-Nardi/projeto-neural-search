# 1 Caso de uso e pergunta base aplicada

> **Status:** primeiro rascunho, a revisar pela dupla.
> **Convenções:** vírgula decimal; texto impessoal; remissões no formato "(ver seção 7)". Pontos ainda não decididos ou não implementados aparecem como **[PENDENTE]**.

## 1.1 Caso de uso

O caso de uso é uma plataforma de descoberta de jogos eletrônicos. O visitante descreve em texto livre o que procura, e o sistema devolve uma lista ordenada de jogos do catálogo. Não há autenticação, perfil nem histórico de usuário. A plataforma é própria, sem integração com o site de origem dos dados, e serve como demonstração do experimento.

Os dados são o recorte *Video Games* do Amazon Reviews 2023 (McAULEY LAB, 2024). O catálogo contém 46.533 itens cuja categoria termina em *Games* (ver seção 2).

Adotou-se a busca textual em vez da recomendação baseada em histórico. Entre os usuários que avaliaram jogos, 75% registram uma única avaliação de jogo, o que não fornece histórico suficiente para a maior parte deles.

## 1.2 Pergunta base aplicada

A pergunta base da disciplina é: como escolher poucos itens relevantes num catálogo grande, com rapidez suficiente para que o usuário não precise esperar? Neste caso de uso, ela assume a seguinte forma: **dado um texto livre, como selecionar, entre 46.533 jogos, uma lista curta que contenha o jogo adequado, em tempo compatível com uma busca interativa?**

A pergunta envolve duas exigências, avaliadas separadamente:

a) **qualidade:** o jogo relevante deve estar entre os candidatos recuperados e em posição alta na lista;
b) **tempo de resposta:** a consulta deve ser processada e respondida sem espera perceptível.

**[PENDENTE]** Definir o limite numérico de latência e a máquina de referência da medição.

A solução é analisada segundo a arquitetura em duas etapas. A geração de candidatos reduz o catálogo a 100 itens e é avaliada principalmente pelo Recall@100, a proporção das consultas em que o jogo relevante está entre esses 100. A qualidade da ordenação no topo da lista é avaliada principalmente pelo NDCG@10 (*Normalized Discounted Cumulative Gain*), que considera os 10 primeiros resultados e é maior quanto mais alta for a posição do jogo relevante. Os métodos léxicos, que comparam as palavras da consulta com as do texto do item, usam a mesma pontuação para selecionar os candidatos e ordená-los.

## 1.3 Formulação da tarefa

Não há registros de buscas reais associados ao catálogo. Por isso, a consulta é simulada pelo texto de uma avaliação, e o jogo avaliado é o único item relevante, procedimento adaptado do Amazon-C4 (HOU *et al.*, 2024). Nele, avaliações de nota 5 são reescritas pelo ChatGPT como consultas, sem o nome do produto. Neste trabalho, usa-se o texto original de avaliações com nota 4 ou 5 e pelo menos 100 caracteres. Sem a reescrita, a consulta pode citar o título do jogo, o que pode facilitar o acerto (ver seção 7). A avaliação fornece a entrada e o gabarito; ela não integra o conteúdo pesquisado.

**Quadro 1** — Campos utilizados na tarefa de busca

| Origem | Campo | Uso |
|---|---|---|
| Metadados do item | título, *features* e descrição | texto pesquisado de cada jogo |
| Metadados do item | imagem e preço | exibição |
| Avaliação (consulta) | texto | simula a busca digitada |
| Avaliação (consulta) | `parent_asin` | gabarito: o jogo que deve ser recuperado |
| Avaliação (consulta) | nota e tamanho do texto | seleção das consultas |
| Avaliações do treino | quantidade por jogo | método de popularidade e métrica de novidade |
| Avaliações do treino | nota média | exibição |

Fonte: elaborado pelos autores.

O texto das avaliações não é indexado. Assim, nenhum método encontra um jogo pelo que outros usuários escreveram sobre ele. A inclusão de avaliações do treino na representação do item não foi testada.

A Figura 1 apresenta um caso real do conjunto de validação, buscado com o BM25 (*Best Matching 25*), um método léxico que pontua cada jogo pelos termos em comum com a consulta.

**Figura 1** — Exemplo de consulta no BM25, da avaliação à lista ordenada (validação, consulta `val_08279`)

![Fluxo em três passos: o texto de uma avaliação é a consulta; o BM25 pontua os 46.533 jogos do catálogo; o jogo avaliado, Hasbro Game Night (Nintendo Switch), aparece na primeira posição da lista. Uma linha tracejada indica que o gabarito não entra na busca.](../figuras/06_exemplo_consulta.png)

Fonte: elaborado pelos autores, com dados de McAuley Lab (2024).

A consulta não menciona o título do item relevante, mas compartilha com o texto dele os termos *Monopoly*, *Risk*, *Trivial* e *Pursuit*. O gabarito não é informado ao método e serve apenas para conferir a posição obtida. O caso foi escolhido para ilustração e não representa o desempenho médio (ver seção 5).

## 1.4 Métodos comparados e perguntas de avaliação

Comparam-se a ordenação por popularidade, que ignora a consulta, os métodos léxicos TF-IDF (*Term Frequency–Inverse Document Frequency*) e BM25 e a busca neural por similaridade entre *embeddings*, vetores que representam o significado dos textos (ver seção 3). **[PENDENTE]** Confirmar o modelo neural e a inclusão da busca híbrida.

O Quadro 2 relaciona as perguntas de avaliação às evidências usadas para respondê-las. Nele, K é o número de resultados considerados. O MRR (*Mean Reciprocal Rank*) é a média do inverso da posição do jogo relevante, contada como zero quando ele fica fora dos K primeiros. A busca aproximada de vizinhos mais próximos (ANN) compara a consulta com apenas parte dos itens, em troca de velocidade. O *ANN Recall* mede a fração dos resultados da busca exata que a busca aproximada reproduz.

**Quadro 2** — Perguntas de avaliação

| Pergunta | Evidência | Seções |
|---|---|---|
| A busca neural recupera itens mais relevantes do que as alternativas simples? | Recall@K, NDCG@K e MRR, com métricas de qualidade da lista | 5 e 6 |
| Quanto se perde com a busca aproximada em relação à exata e quanto se ganha em velocidade? | *ANN Recall* e latência | 4 |
| Os resultados podem estar inflados por vazamento de dados, viés ou escolha de métrica? | divisão temporal, análise por segmentos e remoção do título das consultas | 2, 5 e 7 |

Fonte: elaborado pelos autores.

**[PENDENTE]** As medições de busca aproximada e de remoção do título ainda não constam dos resultados.

## 1.5 Delimitação

O estudo mede a capacidade de associar um texto ao jogo que ele descreve. Não mede a satisfação do usuário, a intenção de compra nem a utilidade de outros jogos igualmente adequados, contados como erro. Uma avaliação é escrita após o uso do produto e pode diferir de uma busca feita antes dele. Essas limitações e a proposta de teste A/B são tratadas na seção 7.

## Referências desta seção

HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

McAULEY LAB. **Amazon Reviews 2023**. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.
