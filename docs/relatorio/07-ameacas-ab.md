# 7 Ameaças à validade e proposta de teste A/B

> **Status:** aplicada no Google Docs em 01/12 (Figura 7 a inserir).
> **Convenções:** vírgula decimal; texto impessoal; **[PENDENTE]** marca o que falta. A numeração do quadro e da tabela pode mudar quando as seções 4 a 6 forem escritas.

## 7.1 Ameaças à validade

Esta seção responde se os resultados são confiáveis ou podem estar inflados por vazamento de dados, viés ou métrica mal escolhida. O Quadro 6 reúne as principais ameaças e o tratamento dado a cada uma.

**Quadro 6** — Ameaças à validade dos resultados, agrupadas em vazamento, viés e métrica, com o efeito possível e o tratamento adotado

| Ameaça | Efeito possível | Tratamento |
|---|---|---|
| **Vazamento:** informação do futuro no treino | resultados melhores que os de um sistema real | divisão por data; texto dos jogos com avaliações só do treino; parâmetros escolhidos só na validação |
| **Vazamento:** título do jogo na consulta | acerto por cópia do nome | medido pela remoção do título (Tabela 2) |
| **Vazamento:** dados posteriores nos atributos dos jogos | metadados são de 2023, e os votos das avaliações incluem os dados após o treino | declarado; não há versão histórica desses campos |
| **Vazamento:** dados usados no modelo neural | modelo ajustado nas consultas avaliadas | **[PENDENTE]** confirmar o pré-treino e o ajuste do BGE-M3 |
| **Viés:** popularidade | jogos populares concentram avaliações e ganham mais texto | análise separada de jogos conhecidos e novos; medida de novidade |
| **Viés:** recorte do catálogo | jogos sem categoria ficam fora, e há itens que não são jogos | mesmo catálogo para todos os métodos; itens suspeitos sinalizados |
| **Viés:** seleção das consultas | só avaliações positivas, longas e escritas após o uso | declarado; o resultado vale para esse tipo de texto |
| **Viés:** mudança entre períodos | a nota 1 passa de 10,8% no treino para 16,2% no teste | avaliação no teste, posterior ao ajuste |
| **Métrica:** um único item relevante | outros jogos adequados contam como erro | métricas usadas para comparar métodos, e não como medida de satisfação |
| **Métrica:** escolha única de métrica | um método pode vencer em acerto e perder em ordem ou variedade | recuperação, ordenação e qualidade da lista avaliadas juntas |
| **Métrica:** ajuste repetido na validação | parâmetros adaptados à validação | conferência em outra metade da validação; teste reservado |

Fonte: elaborado pelos autores.

Dois pontos merecem detalhe. No catálogo, um classificador de títulos (n-gramas de caracteres e regressão logística, 92,8% de acurácia) indicou 3.776 jogos entre os itens sem categoria, que acrescentariam cerca de 3% às consultas; os itens com categoria incompleta, entre jogos e consoles, somariam 28%. Eles não foram incluídos para evitar a entrada de acessórios. No sentido oposto, 792 itens do catálogo (1,7%) foram marcados como suspeitos de não serem jogos. Além disso, um mesmo usuário pode ter textos diferentes sobre o mesmo jogo no treino e no teste.

## 7.2 Efeito do título na consulta

Algumas avaliações usadas como consulta escrevem o nome completo do jogo, o que facilita o acerto. Isso ocorre em 456 consultas de validação (3,1%). Para medir o efeito, o nome foi apagado dessas consultas, e a busca foi repetida. A Tabela 2 mostra o Recall@100, a proporção das consultas em que o jogo correto aparece entre os 100 primeiros.

**Tabela 2** — Recall@100 na validação com o nome do jogo na consulta e depois de apagá-lo

| Consultas avaliadas | Método | Com o nome | Sem o nome |
|---|---|---:|---:|
| 456 que citam o nome | BM25 | 0,888 | 0,386 |
| 456 que citam o nome | TF-IDF | 0,897 | 0,360 |
| Todas (14.595) | BM25 | 0,381 | 0,365 |
| Todas (14.595) | TF-IDF | 0,360 | 0,343 |

Fonte: elaborado pelos autores.

Sem o nome, o BM25 deixa de encontrar o jogo em cerca de metade das 456 consultas: o acerto passa de 89 para 39 em cada 100. Na média de todas as consultas, a queda é de cerca de 2 pontos percentuais, porque poucas citam o nome. Partes do nome continuam nos textos, de modo que a dependência pode ser maior que a medida. **[PENDENTE]** Repetir a medição com o BGE-M3.

## 7.3 Teste A/B entre métodos

O teste A/B compara duas alternativas, A e B, sobre as mesmas consultas e verifica se a diferença entre elas é maior que a esperada pelo acaso. Para cada consulta, calcula-se a diferença B − A, e um intervalo de confiança de 95% é obtido por reamostragem (*bootstrap*, 1.000 repetições). Quando o intervalo não inclui zero, considera-se que há diferença. A Tabela 3 apresenta as comparações nas 14.595 consultas de validação.

**Tabela 3** — Teste A/B entre os métodos e entre as versões do texto, na validação, com a diferença B − A e o intervalo de confiança de 95%

| A → B | Recall@100 (A → B) | Diferença [IC 95%] | NDCG@10 (A → B) | Diferença [IC 95%] |
|---|---:|---:|---:|---:|
| Popularidade → TF-IDF | 0,060 → 0,360 | +0,300 [+0,292; +0,310] | 0,005 → 0,099 | +0,094 [+0,090; +0,098] |
| TF-IDF → BM25 | 0,360 → 0,381 | +0,021 [+0,017; +0,025] | 0,099 → 0,132 | +0,033 [+0,030; +0,035] |
| TF-IDF → TF-IDF com avaliações | 0,360 → 0,428 | +0,068 [+0,063; +0,072] | 0,099 → 0,130 | +0,031 [+0,029; +0,034] |
| BM25 → BM25 com avaliações | 0,381 → 0,449 | +0,068 [+0,063; +0,073] | 0,132 → 0,166 | +0,034 [+0,031; +0,038] |
| TF-IDF → BM25, ambos com avaliações | 0,428 → 0,449 | +0,021 [+0,017; +0,026] | 0,130 → 0,166 | +0,036 [+0,032; +0,039] |
| Melhor léxico → BGE-M3 | **[PENDENTE]** | **[PENDENTE]** | **[PENDENTE]** | **[PENDENTE]** |

Fonte: elaborado pelos autores.

Em todas as comparações medidas, B supera A, e nenhum intervalo inclui zero. O BM25 com avaliações tem os maiores valores. A Figura 7 mostra, na demonstração, se o ganho das avaliações se mantém nos jogos com e sem avaliações no treino.

**Figura 7** — Página de métricas da demonstração: Recall@100 e NDCG@10 sem e com avaliações (*reviews*), no geral, em jogos conhecidos e em jogos novos, na validação

![Resumo da comparação sem e com avaliações.](../figuras/web/06_metricas_resumo.png)

Fonte: elaborado pelos autores.

O ganho vem dos jogos que já tinham avaliações. Nos jogos novos, o texto ampliado piora os dois métodos, e os intervalos de confiança confirmam a queda de Recall@100: −0,016 [−0,021; −0,011] no BM25 e −0,008 [−0,011; −0,005] no TF-IDF. A ressalva é relevante porque 52,1% das consultas de teste procuram jogos novos. **[PENDENTE]** Incluir o método neural e confirmar as comparações no teste. Um experimento com visitantes da plataforma, não realizado, mostraria se as vantagens também aparecem no uso.
