## Análise exploratória dos dados

Esta seção registra o que foi medido na primeira passada de exploração (12/11/2026). As decisões que os achados levantam estão listadas no final, com a recomendação para cada uma.

### Fonte, estrutura dos arquivos e método

- **Fonte:** Amazon Reviews 2023 (McAuley Lab, UCSD), recorte Video Games.
- **Arquivos:** dois arquivos `.jsonl.gz`. O de reviews traz nota, título, texto, `user_id`, `parent_asin`, timestamp, compra verificada e votos de utilidade. O de metadados traz título, descrição, features, preço, imagens e categorias do item.
- **Método:** as consultas foram feitas com DuckDB, um banco de dados analítico que roda localmente e consulta arquivos diretamente com SQL. A base foi analisada por completo, sem amostragem.
- **Registro:** os números vêm do notebook `notebooks/01_exploracao_inicial.ipynb` e de três consultas complementares (cold start, recorte só de jogos e confirmação do split oficial).

### Volume e esparsidade

| Medida | Valor |
|---|---|
| Reviews | 4.624.615 |
| Usuários | 2.766.656 |
| Itens | 137.249 |
| Período | 1998-11 a 2023-09 |
| Reviews por usuário (média) | 1,67 |
| Densidade da matriz usuário × item | 0,0012% |

A matriz usuário × item (linhas = usuários, colunas = itens, células = avaliações) tem 0,0012% das células preenchidas.

### Distribuição das notas

| Nota | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| % das reviews | 12,7 | 5,4 | 7,4 | 13,3 | 61,1 |

- A distribuição tem formato em "J": a nota 5 concentra a maioria, a nota 1 forma um segundo pico menor, e as notas 2 e 3 são raras.
- Notas maiores ou iguais a 4 cobrem 74% das reviews.
- A distribuição muda com o tipo de compra: a nota 5 representa 63,2% das reviews de compras verificadas e 48,4% das não verificadas. A nota 1 representa 12,1% e 16,8%, respectivamente.

### Atividade dos usuários

| Reviews por usuário | 1 | 2 | 3-4 | 5-9 | 10-19 | 20-49 | 50+ |
|---|---|---|---|---|---|---|---|
| % dos usuários | 72,2 | 15,5 | 8,0 | 3,3 | 0,8 | 0,2 | menos de 0,1 |

- Média: 1,67 reviews por usuário. Mediana: 1. O usuário mais ativo tem 664 reviews.
- No recorte só de jogos, 75,3% dos usuários têm 1 review.

A maioria dos usuários não tem histórico anterior de avaliações.

**k-core.** O k-core é o subconjunto em que todo usuário e todo item têm pelo menos k interações, calculado de forma iterativa. Foi medido sobre pares usuário-item distintos.

| k | Interações | Usuários | Itens |
|---|---|---|---|
| 2 | 2,48 M | 732 mil | 79 mil |
| 5 | 815 mil | 95 mil | 25,6 mil |
| 10 | 197 mil | 11,7 mil | 5,3 mil |

Com k=5, restam 95 mil dos 2.766.656 usuários. O k-core mantém apenas usuários ativos e itens com muitas interações.

### Popularidade dos itens

| Medida | Valor |
|---|---|
| Top 1% dos itens | 40,7% das reviews |
| Top 10% dos itens | 80% das reviews |
| Mediana de reviews por item | 4 |

A distribuição tem cauda longa: poucos itens concentram a maior parte das reviews, e o item típico tem poucas. Entre os itens mais populares aparecem protetor de tela, headset e controle, que não são jogos.

### Distribuição temporal

- O volume de reviews cresce a partir de 2013 e tem pico em 2020, com 521 mil reviews.
- 2023 está incompleto: os dados vão até setembro.
- Antes de 2010, menos de 40% das compras são verificadas.

**Split oficial por timestamp.** Os cortes foram conferidos no site oficial do dataset.

| Janela | Período | Reviews |
|---|---|---|
| Treino | até 2021-08-11 (`t1 = 1628643414042`) | 3,9 M |
| Validação | de 2021-08-11 a 2022-07-16 (`t2 = 1658002729837`) | 349 mil |
| Teste | depois de 2022-07-16 | 370 mil |

### Cold start no split oficial

Cold start é a situação em que o usuário ou o item avaliado no teste não aparece no treino.

| Medida | Catálogo completo | Somente jogos |
|---|---|---|
| Reviews do teste feitas por usuário que existia no treino | 22% | 17% |
| Reviews do teste sobre itens conhecidos no treino | 54% | 52% |
| Itens avaliados no teste que não existiam no treino | 48% | 30,7% |

- Em 78% das reviews do teste no catálogo completo, o usuário não tem registro no treino.
- Quase metade dos itens avaliados no teste não existia no treino.

### Composição do catálogo

O recorte Video Games inclui jogos e outros produtos: headset, mouse, teclado, controle, console e capas. Também apareceu um produto anticaspa na amostra.

- Filtrando por `categories[-1] = 'Games'` (último nível da categoria), ficam 46,5 mil itens e 1,5 M de reviews, o que corresponde a cerca de 33% das reviews do catálogo.
- 12,6 mil itens não têm categoria.
- O campo `main_category` inclui valores como "Computers" e "All Electronics".

**Catálogo completo × somente jogos**

| Medida | Catálogo completo | Somente jogos |
|---|---|---|
| Itens | 137 mil | 46,5 mil |
| Reviews | 4,6 M | 1,5 M |
| Usuários | 2.766.656 | 918 mil |
| Itens sem descrição | 37,7% | 16,4% |
| Itens só com título | 19,2% | 9,0% |
| Top 1% dos itens | 40,7% das reviews | 37,6% das reviews |
| Notas 5 | 61% | 61% |
| Notas maiores ou iguais a 4 | 74% | 76% |
| Usuários com 1 review | 72% | 75% |

### Qualidade do texto

**Texto dos itens (catálogo completo)**

| Campo | Itens sem o campo |
|---|---|
| Título | 0% |
| Descrição | 37,7% |
| Features | 28,8% |
| Só o título (sem descrição e sem features) | 19,2% |

No recorte só de jogos, 16,4% dos itens estão sem descrição e 9,0% têm só o título.

**Texto das reviews**

- A mediana é de 129 caracteres.
- 25,9% das reviews têm menos de 50 caracteres (por exemplo, "Great game!").
- Parte das reviews fala de entrega ou preço, e não do produto.

### Integridade dos dados

- Reviews sem metadados: 0. Toda review tem item correspondente no arquivo de metadados.
- Pares usuário-item repetidos: 57.967.
- Identificadores: 167 mil `asin` para 137 mil `parent_asin`. O `asin` identifica uma variante do produto (por exemplo, edição ou plataforma), e o `parent_asin` agrupa as variantes.

### Pontos de atenção identificados

Riscos identificados e situação de cada um:

1. **Título do jogo no texto da review.** 1,9% das reviews de jogos do teste citam o título completo do jogo (3,6% entre as de 100 caracteres ou mais). É um limite inferior, porque menções parciais, como o nome da franquia, não entram na conta. Se uma review for usada como consulta, o título dentro do texto pode permitir o casamento direto com o título do item.
2. **Período de treino do BLaIR.** O BLaIR foi treinado com dados do mesmo dataset. O código oficial de pré-treino (`sample_pretraining_data.py`) descarta as reviews a partir de t1 (11/08/2021). O modelo não viu reviews da validação nem do teste. Os metadados dos itens, porém, são um retrato de 2023.
3. **Concentração de popularidade.** O top 1% dos itens concentra 40,7% das reviews. O efeito dessa concentração sobre as métricas de acerto ainda não foi medido.
4. **Pares repetidos.** Os 57.967 pares usuário-item repetidos ainda não foram tratados. Se o mesmo par aparecer em treino e teste, há risco de vazamento.

### Decisões em aberto

| Decisão | Achados relacionados | Decisão tomada |
|---|---|---|
| Enquadramento: busca por texto (texto da review para jogo) ou recomendação por histórico do usuário | 72% dos usuários com 1 review; média de 1,67 reviews por usuário; 22% das reviews do teste vêm de usuários presentes no treino; 48% dos itens do teste ausentes no treino | Busca: texto da review como consulta e o jogo avaliado como alvo. A recomendação por histórico não teria dados para 83% das reviews de teste de jogos. |
| Escopo do catálogo: todos os itens ou só jogos | 46,5 mil itens de jogos, cerca de 33% das reviews; 12,6 mil itens sem categoria; texto dos itens: 16,4% sem descrição nos jogos contra 37,7% no catálogo completo | Somente jogos (46,5 mil itens): o texto dos itens é mais completo e as demais estatísticas se mantêm. |
| Definição de relevância | 61,1% das notas são 5; 74% das reviews têm nota maior ou igual a 4; 12,7% têm nota 1 | Consultas: reviews com nota maior ou igual a 4. Relevante: o jogo avaliado. Nota 5 como teste de sensibilidade. |
| Recorte de usuários e itens (k-core ou não) e divisão temporal | k-core: k=5 mantém 95 mil usuários e 25,6 mil itens; split oficial com t1 e t2; 2023 incompleto; compras verificadas antigas | Sem k-core; split oficial (t1, t2); deduplicar pares usuário-item. O pré-treino do BLaIR usa só reviews anteriores a t1, então não viu validação nem teste. |
| Texto que representa cada item | 37,7% sem descrição, 28,8% sem features, 19,2% só com título (catálogo completo); 9,0% só com título nos jogos | Título + features + descrição, nessa ordem, para que o limite de tamanho dos modelos corte a descrição. Itens sem descrição e sem features ficam só com o título. |
| O que a saída da recomendação exibe | O `parent_asin` identifica o item em todas as reviews e metadados; o `asin` identifica só uma variante (167 mil `asin` para 137 mil `parent_asin`) | Título e link do produto na Amazon, montado a partir do `parent_asin` (`https://www.amazon.com/dp/{parent_asin}`). O link serve só para exibição e não entra no texto vetorizado. A conferir: se o link abre para itens antigos ou descontinuados, e que ele pode levar a uma variante diferente da avaliada. |
| Filtro de reviews curtas | 25,9% das reviews com menos de 50 caracteres; mediana de 129 caracteres | Reviews com 100 caracteres ou mais (critério do Amazon-C4). Reportar também o resultado sem as reviews que citam o título do jogo (3,6%). |
