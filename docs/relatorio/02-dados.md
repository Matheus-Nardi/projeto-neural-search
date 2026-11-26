# 2 Dados, definição de relevância e divisão temporal

> **Status:** 2.3 a 2.7 em versão enxuta, espelho da seção 4 do Documento de Escopo no Google Docs. 2.1 e 2.2 mantêm o rascunho anterior.
> **Convenções:** vírgula decimal; texto impessoal; cada número tem origem em `docs/diario-exploracao.md` e nos scripts de `scripts/`. Remissões no formato "(ver seção 7)". Pontos ainda não decididos pela dupla aparecem como **[PENDENTE]**.

Esta seção descreve o conjunto de dados, delimita o escopo do experimento e registra as decisões que definem o que é uma consulta, o que é um item relevante e como os dados são divididos entre treino, validação e teste. Cada decisão é apresentada com o achado que a motiva, a alternativa descartada e o custo assumido. Os custos que afetam a validade dos resultados são retomados na seção 7.

## 2.1 Conjunto de dados

O experimento utiliza o Amazon Reviews 2023 (McAULEY LAB, 2024), coletado pelo McAuley Lab da Universidade da Califórnia em San Diego e publicado com o artigo que apresenta o modelo BLaIR (HOU et al., 2024). A base completa contém 571,54 milhões de avaliações, 54,51 milhões de usuários e 48,19 milhões de itens, distribuídos em 33 categorias, entre maio de 1996 e setembro de 2023.

Utilizou-se o recorte Video Games, composto por dois arquivos. O arquivo de avaliações registra nota, título, texto, identificador do usuário, identificador do item (`parent_asin`), data e hora, indicador de compra verificada e votos de utilidade. O arquivo de metadados registra título, descrição, características (*features*), preço, imagens e categorias do item. O recorte contém 4.624.615 avaliações, 2.766.656 usuários e 137.249 itens, de novembro de 1998 a setembro de 2023. Todas as avaliações têm item correspondente nos metadados.

O conjunto atende aos requisitos da pergunta base por três características: catálogo suficientemente grande para comparar busca exata e aproximada (ANN); texto disponível para itens e avaliações, que é a entrada dos modelos de embedding; e *timestamp* em cada avaliação, que permite a divisão temporal entre passado e futuro.

A análise descrita nesta seção foi realizada sobre a base completa, sem amostragem, com consultas SQL em DuckDB (`notebooks/01_exploracao_inicial.ipynb` e `scripts/`).

## 2.2 Caracterização dos dados

**Tabela 1.** Volume do recorte Video Games, catálogo completo e somente jogos.

| Medida | Catálogo completo | Somente jogos |
|---|---|---|
| Itens | 137.249 | 46,5 mil |
| Avaliações | 4,6 M | 1,5 M |
| Usuários | 2.766.656 | 918 mil |
| Itens sem descrição | 37,7% | 16,4% |
| Itens só com título | 19,2% | 9,0% |
| Participação do top 1% dos itens nas avaliações | 40,7% | 37,6% |
| Usuários com uma única avaliação | 72% | 75% |

Quatro características dos dados orientam as decisões seguintes.

**Esparsidade.** A média é de 1,67 avaliação por usuário (mediana 1) e a densidade da matriz usuário × item é de 0,0012%. A Figura 1 mostra a distribuição: 72,2% dos usuários têm uma avaliação, 15,5% têm duas e apenas 4,3% têm cinco ou mais.

**Concentração de popularidade.** O 1% de itens mais avaliado concentra 40,7% das avaliações, e os 10% mais avaliados concentram 80%. A mediana é de 4 avaliações por item. A distribuição tem cauda longa, o que favorece um preditor baseado em popularidade nas métricas de acerto (seção 3).

**Distribuição das notas.** A distribuição tem forma de "J": a nota 5 representa 61,1% das avaliações, a nota 4 representa 13,3% e a nota 1 representa 12,7%. As notas 2 e 3 somam 12,8%.

**Evolução temporal.** O volume cresce a partir de 2013 e atinge o máximo em 2020 (521 mil avaliações). Os dados de 2023 vão até setembro. A Figura 4 apresenta o volume mensal.

> **Figuras:** `figuras/02_reviews_por_usuario.png` (Figura 1), `figuras/03_concentracao_popularidade.png` (Figura 2), `figuras/01_notas.png` (Figura 3), `figuras/04_reviews_por_mes_split.png` (Figura 4). Renumerar na versão final conforme a ordem de citação.

## 2.3 Enquadramento: busca textual

Adotou-se busca textual. A consulta é o texto de uma avaliação e o item relevante é o jogo avaliado, como no Amazon-C4 (HOU *et al.*, 2024). A recomendação por histórico não é viável, pois 72% dos usuários têm uma única avaliação. No teste, 83% das avaliações de jogos vêm de usuários ausentes no treino. O k-core manteria só usuários ativos, e com k = 5 restam 95 mil dos 2.766.656. O custo é que uma avaliação descreve um jogo já experimentado, não uma necessidade em aberto. O resultado mede a associação entre descrição e jogo, e não a satisfação do usuário. A seção 7 do relatório trata dessa limitação.

## 2.4 Escopo do catálogo: somente jogos

O catálogo contém os 46,5 mil itens cuja categoria termina em Games. Os demais são acessórios e hardware, que concentram 68% das avaliações de nota 1. Entre os jogos, os itens sem descrição caem de 37,7% para 16,4%. Ficam de fora 12.637 itens sem categoria e 5.709 com categoria incompleta. Um classificador de título, com 93,3% de acurácia, indicou 3.776 jogos entre os sem categoria. Eles somariam 452 consultas às 14.726 do teste completo, um ganho de 3,1%. Incluí-los exigiria definir à mão as categorias de acessório e aceitaria não jogos no catálogo. Como todos os métodos usam o mesmo catálogo, a exclusão não favorece nenhum. O custo é perder jogos de categoria incompleta, como os de PC e de consoles antigos.

## 2.5 Definição de relevância e de consultas

A consulta é o texto de uma avaliação de jogo do teste com 100 caracteres ou mais e nota 4 ou 5. Avaliações de nota 1 a 3 não entram. O mínimo de 100 caracteres segue o Amazon-C4 e elimina textos como "Great game!". Com o teste até março de 2023 e sem textos repetidos (ver 2.6), são 12.085 consultas. O item relevante é o jogo avaliado, um por consulta. Outros jogos adequados contam como erro, o que reduz as métricas absolutas e mantém a comparação entre métodos. Só 1,9% das avaliações do teste citam o título completo do jogo. Os resultados serão apresentados com e sem essas consultas.

## 2.6 Divisão temporal e tratamento dos dados

Adotou-se a divisão oficial por *timestamp*, com cortes em 11/08/2021 e 16/07/2022. Ela deixa 3,9 milhões de avaliações no treino, 349 mil na validação e 370 mil no teste. O teste termina em março de 2023, porque o volume mensal cai de 38,2 mil avaliações em março para 5,5 mil em agosto, provavelmente pelo fim da coleta. A taxa de nota 1 nos jogos sobe de 10,8% no treino para 17,2% na validação e 16,0% no teste. Por isso os parâmetros são ajustados na validação. Entre os jogos, 21.257 pares usuário-item (1,4% do total) têm mais de uma linha: em 15.947 o texto é o mesmo e em 5.310 há textos diferentes, sempre de variantes (`asin`) diferentes. Removem-se, antes da divisão, apenas os textos repetidos do mesmo usuário no mesmo jogo, mantendo o mais antigo. Textos diferentes permanecem, pois cada um é uma consulta distinta e nenhum método usa o histórico do usuário; por isso um mesmo par pode ocorrer no treino e no teste com textos diferentes (ver seção 7). O item é identificado por `parent_asin`. Entre os jogos do teste, 30,7% não existem no treino, e os resultados serão separados entre itens conhecidos e novos. O pré-treino do BLaIR descarta avaliações a partir do primeiro corte, e o modelo não viu validação nem teste. Os metadados dos itens, porém, são de 2023. A seção 7 do relatório trata dessa ressalva.

## 2.7 Representação do item e saída do sistema

O texto do item concatena título, *features* e descrição, nessa ordem, para que o limite de *tokens* dos modelos corte a descrição. Itens sem descrição e sem *features*, 9,0% dos jogos, usam só o título. A saída exibe o título e o link da Amazon, montado com `parent_asin`, só para exibição. Falta conferir se o link abre para itens descontinuados. O sistema será uma plataforma própria de descoberta de jogos, sem integração com o site da Amazon. A entrada é um texto livre, sem perfil de usuário. O front-end é uma demo dos resultados do estudo, e o teste A/B da seção 7 será proposto, não executado.

## Referências desta seção

HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

McAULEY LAB. **Amazon Reviews 2023**. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.
