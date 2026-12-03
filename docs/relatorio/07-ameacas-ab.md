# 7 Ameaças à validade e teste A/B

> **Status:** reescrita em 03/12, aprovada por Matheus e aplicada no Google Docs. Versão de 01/12: `git show 47242b0:docs/relatorio/07-ameacas-ab.md`. Decisão de Matheus: sem proposta de teste com usuários.
> **Origem dos números:** Tabela 4, `docs/notas/T11-teste.md`; Tabela 5, `docs/notas/T09.md` e `I01.md`; título apagado no ajustado, `docs/notas/I03b.md`; jogo sem texto, diário de 01/12.

Esta seção verifica se os resultados são confiáveis: primeiro, se as diferenças entre os métodos podem ser acaso; depois, se podem estar infladas por vazamento de dados, viés ou métrica mal escolhida.

## 7.1 O estudo como teste A/B

Um teste A/B compara duas alternativas nas mesmas condições e verifica se a diferença entre elas é maior que a esperada pelo acaso. Este estudo inteiro segue essa lógica: A e B recebem as mesmas 12.085 consultas de teste, pesquisam o mesmo catálogo e são medidos da mesma forma. A Tabela 4 reúne as comparações que sustentam as conclusões.

**Tabela 4** — Testes A/B do estudo: acertos em cada 100 buscas do teste (Recall@100), diferença B − A e intervalo de confiança de 95%

| Pergunta | A | B | Acertos A → B | Diferença [IC 95%] |
|---|---|---|---:|---:|
| O neural pronto vence a busca por palavras? | BM25 | neural original | 39,6 → 32,9 | −6,7 [−7,3; −6,0] |
| E depois do ajuste fino? | BM25 | neural ajustado | 39,6 → 62,0 | **+22,4** [+21,5; +23,3] |
| Quanto o ajuste fino acrescenta? | neural original | neural ajustado | 32,9 → 62,0 | **+29,1** [+28,2; +29,8] |
| Avaliações no texto ajudam o BM25? | BM25 | BM25 com avaliações | 39,6 → 44,0 | +4,4 [+3,9; +4,9] |
| E ajudam o neural ajustado? | neural ajustado | o mesmo, com avaliações | 62,0 → 61,5 | −0,5 [−0,8; −0,2] |
| Combinar listas ajuda? | neural ajustado | híbrido de 3 listas | 62,0 → 62,8 | +0,8 [+0,5; +1,0] |

Fonte: elaborado pelos autores.

O intervalo de confiança mostra até onde a diferença poderia variar se as consultas sorteadas fossem outras. Ele é obtido repetindo o cálculo 1.000 vezes com consultas sorteadas do próprio teste (*bootstrap*). Quando não inclui zero, a diferença não é atribuída ao acaso, o que ocorre em todas as linhas. Isso não basta para adotar B: o híbrido ganha menos de 1 acerto em cada 100 buscas e ordena pior os 10 primeiros (ver seção 5).

## 7.2 Os resultados podem estar inflados?

O Quadro 7 resume os riscos, o que foi feito e o que ainda limita as conclusões.

**Quadro 7** — Riscos à confiabilidade dos resultados, tratamento adotado e limitação que permanece

| Risco | O que foi feito | O que permanece |
|---|---|---|
| **Vazamento:** o modelo viu o futuro? | treino só com o passado; teste posterior, medido uma única vez | não se sabe quais textos o BGE-M3 viu antes deste estudo |
| **Vazamento:** a consulta entrega o nome do jogo? | nome apagado e busca repetida (Tabela 5) | partes do nome e apelidos continuam no texto |
| **Vazamento:** os dados dos jogos são posteriores? | avaliações no texto somente do treino | descrições e votos das avaliações foram coletados em 2023 |
| **Viés:** jogos populares são favorecidos? | resultados separados entre jogos novos e conhecidos | o híbrido com popularidade piora nos jogos novos |
| **Viés:** avaliação é igual a uma busca? | mesmo tipo de consulta para todos os métodos | só textos positivos e longos, escritos após o uso |
| **Viés:** o catálogo só tem jogos? | mesmo catálogo para todos os métodos | 1,7% dos itens são suspeitos, e jogos sem categoria ficaram de fora |
| **Métrica:** só um jogo é considerado certo | métricas usadas apenas para comparar métodos | outros jogos adequados contam como erro |
| **Métrica:** a validação foi usada muitas vezes | métodos fixados antes do teste | os números da validação podem ser otimistas |

Fonte: elaborado pelos autores.

Dois resultados ajudam a avaliar esses riscos. O acerto do neural ajustado quase não mudou da validação para o teste, de 63 para 62 em cada 100 buscas, sinal de que a escolha na validação não inflou o resultado de forma relevante. Por outro lado, na validação, um jogo sem título nem descrição apareceu em 1º lugar em cerca de 31% das buscas do neural ajustado. Sem texto, o vetor dele é genérico e fica próximo de muitas avaliações. O jogo foi mantido na medição, para não mudar as regras depois de ver o resultado, e retirado apenas da demonstração.

## 7.3 O nome do jogo na consulta faz diferença?

Em 456 consultas da validação (3,1%), a avaliação escreve o nome completo do jogo, o que facilita o acerto. A Tabela 5 compara a busca com o nome (A) e sem ele (B).

**Tabela 5** — Acertos em cada 100 buscas da validação (Recall@100), com o nome do jogo na consulta e depois de apagá-lo

| Método | 456 consultas que citam o nome: com → sem | Todas as 14.595 consultas: com → sem |
|---|---:|---:|
| TF-IDF | 89,7 → 36,0 | 36,0 → 34,3 |
| BM25 | 88,8 → 38,6 | 38,1 → 36,5 |
| Neural original | 79,2 → 30,5 | 30,0 → 28,4 |

Fonte: elaborado pelos autores.

O nome pesa muito quando aparece, mas aparece pouco: no total, a queda fica em torno de 2 acertos em cada 100 buscas. O neural ajustado passou por um teste mais rígido, em 3.000 consultas da validação, que apaga da avaliação todas as palavras do título do jogo correto. Ele caiu de 62 para 46 acertos em cada 100 buscas, e o BM25, de 38 para 13. Portanto, a vantagem do neural ajustado não vem de copiar o nome.

## 7.4 Resposta à terceira pergunta

Os resultados são confiáveis **para comparar os métodos**: as diferenças principais são maiores que o acaso, foram medidas em dados posteriores ao treino e se mantêm sem o nome do jogo. Eles não medem a satisfação do usuário nem garantem o mesmo desempenho em buscas curtas, digitadas por visitantes reais.
