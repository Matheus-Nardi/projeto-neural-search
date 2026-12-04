# 2 Dados, definição de relevância e divisão temporal

> **Status:** versão enxuta, aplicada no Google Docs em 01/12 (figuras pendentes).
> **Convenções:** vírgula decimal; texto impessoal. Os trechos marcados com [FIGURA] descrevem o que cada figura, inserida à mão, precisa mostrar.

## 2.1 Dados e catálogo

Utiliza-se o recorte *Video Games* do Amazon Reviews 2023 (McAULEY LAB, 2024), composto por um arquivo de avaliações (nota, texto, usuário, item, data e votos de utilidade) e um de metadados (título, descrição, *features*, preço, imagens e categorias). O recorte tem 4.624.615 avaliações, 2.766.656 usuários e 137.249 itens, de novembro de 1998 a setembro de 2023, e foi analisado por completo com DuckDB.

O recorte mistura jogos, acessórios e equipamentos. O catálogo adotado reúne os 46.533 itens cuja categoria termina em *Games* (Figura 1).

**Figura 1** — Seleção do catálogo: dos 137.249 itens do recorte *Video Games* aos 46.533 jogos pesquisados, com os grupos excluídos

[FIGURA: funil. 137.249 itens → 46.533 jogos. Excluídos: acessórios, equipamentos e outros; entre os excluídos, 12.637 itens sem categoria e 5.709 com categoria incompleta.]

Fonte: elaborado pelos autores, com dados de McAuley Lab (2024).

Ficam de fora também jogos sem categoria ou com categoria incompleta na fonte, não incluídos para evitar a entrada de acessórios no catálogo. Como todos os métodos pesquisam os mesmos itens, a escolha vale igualmente para todos; seus efeitos são discutidos na seção 7.

## 2.2 Relevância, consultas e texto do jogo

Uma consulta é o texto de uma avaliação, e o único item relevante é o jogo avaliado (ver seção 1). O Quadro 2 reúne as decisões tomadas e o motivo de cada uma; as limitações que elas trazem são discutidas na seção 7.

**Quadro 2** — Decisões sobre o tipo de busca, as consultas, a relevância e o texto dos jogos, com o motivo de cada uma

| Decisão | Motivo |
|---|---|
| Busca textual, sem recomendação por histórico | 75% dos usuários de jogos têm uma única avaliação |
| Consultas apenas com nota 4 ou 5 | avaliações baixas podem tratar de entrega, preço ou defeito, sem descrever o jogo; a nota 1 soma 12,7% das avaliações do recorte, 68% delas em acessórios e equipamentos |
| Texto com 100 caracteres ou mais | critério do Amazon-C4; textos curtos, como "Great game!", não identificam um jogo |
| Um item relevante por consulta | o conjunto de dados registra o jogo avaliado em cada texto |
| Texto base do jogo: título, *features* e descrição | são os campos que descrevem o produto |
| Variante com até 10 avaliações do treino por jogo, as mais votadas, com até 500 caracteres cada | descrições e consultas podem usar vocabulários diferentes (hipótese testada na seção 5) |

Fonte: elaborado pelos autores.

O tamanho mínimo é contado antes da remoção das marcações HTML; depois dela, 40 consultas de validação e 42 de teste ficam abaixo de 100 caracteres. Também se removem textos repetidos pelo mesmo usuário no mesmo jogo, mantendo o mais antigo (19.221 avaliações de jogos).

## 2.3 Divisão temporal

A divisão usa os cortes oficiais do conjunto de dados, por data (HOU *et al.*, 2024): os métodos aprendem com o passado e são avaliados em consultas posteriores (Figura 2). Os parâmetros são escolhidos na validação, e o teste fica reservado à medição final.

**Figura 2** — Divisão temporal em treino, validação e teste, com o período, o volume e o uso de cada parte

[FIGURA: linha do tempo. Treino, até 11/08/2021: 1.391.241 avaliações de jogos (popularidade e variante com avaliações). Validação, de 11/08/2021 a 16/07/2022: 14.595 consultas (ajuste de parâmetros). Teste, de 16/07/2022 a 31/03/2023: 12.085 consultas (medição final).]

Fonte: elaborado pelos autores, com dados de McAuley Lab (2024).

O teste termina em março de 2023 porque o volume mensal cai de 38,2 mil avaliações nesse mês para 5,5 mil em agosto, provavelmente pelo fim da coleta. A Tabela 1 resume os dois conjuntos de consultas e os segmentos analisados nos resultados.

**Tabela 1** — Consultas de validação e de teste, com a proporção sobre jogos sem avaliação no treino e a proporção que cita o título do jogo

| Medida | Validação | Teste |
|---|---|---|
| Consultas | 14.595 | 12.085 |
| Jogos distintos procurados | 4.087 | 3.740 |
| Consultas sobre jogos novos, sem avaliação no treino | 36,9% | 52,1% |
| Consultas que citam o título completo | 3,1% | 2,7% |

Fonte: elaborado pelos autores.

Mais da metade das consultas de teste procura um jogo novo, que o método de popularidade não recomenda e que não tem avaliações para enriquecer o texto. A taxa de nota 1 nos jogos também sobe, de 10,8% no treino para 16,2% no teste, e os metadados dos itens são de 2023, posteriores ao treino. A seção 7 trata dos jogos novos e da data dos metadados.

## Referências desta seção

HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

McAULEY LAB. **Amazon Reviews 2023**. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.
