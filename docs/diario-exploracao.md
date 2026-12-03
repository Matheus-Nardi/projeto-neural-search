# Diário de exploração

Formato: **vi X → decidimos / precisamos decidir Y** · *(seção do relatório)*
Fonte dos números: `notebooks/01_exploracao_inicial.ipynb` (dados completos, sem amostragem).

## 2026-11-12 — Primeira passada

### Volume e esparsidade
- Vi 4.624.615 reviews, 2.766.656 usuários e 137.249 itens (1998-11 → 2023-09). A média é de **1,67 review por usuário** e a densidade da matriz usuário×item é de 0,0012%.
  → **Precisamos decidir** o enquadramento (decisão 1): com tão pouco histórico por usuário, recomendação por histórico fica fraca para a maioria. A busca (texto → item) usa todas as reviews. *(seções 1, 2)*
- Vi que **72% dos usuários têm só 1 review** e só 4,3% têm 5 ou mais.
  → Num enquadramento de recomendação, quase ¾ dos usuários não têm passado nenhum para prever o futuro. *(seção 2)*

### Recorte (k-core)
- Vi o k-core iterativo sobre pares usuário-item distintos: k=2 → 2,48 M interações / 732 mil usuários / 79 mil itens; **k=5 → 815 mil / 95 mil / 25,6 mil**; k=10 → 197 mil / 11,7 mil / 5,3 mil.
  → **Precisamos decidir** se usamos k-core e qual k. Ele cria viés: fica só quem é ativo e o que é popular. Isso vai para ameaças à validade. *(seções 2, 7)*

### Notas → relevância
- Vi que **61% das notas são 5**, 13% são 4 e 12,7% são 1. A distribuição é em "J", com notas 2 e 3 raras. A proporção muda com o tipo de compra: nota 5 = 63,2% nas verificadas contra 48,4% nas não verificadas (nota 1 = 12,1% contra 16,8%). *(Correção: a primeira versão deste diário dizia "parecida".)*
  → "Nota ≥ 4" cobre 74% das reviews. **Precisamos decidir** a definição de relevância (decisão 3). *(seção 2)*

### Popularidade
- Vi que **o top 1% dos itens concentra 40,7% das reviews**, o top 10% concentra 80% e a mediana é de 4 reviews por item (cauda longa forte).
  → O baseline de popularidade deve ser forte nas métricas de acerto. Métricas de cobertura e novidade serão essenciais para mostrar o que o neural agrega. *(seções 3, 5)*

### Tempo → divisão temporal
- Vi que o volume cresce a partir de 2013, tem pico em 2020 (521 mil) e que 2023 está incompleto (até setembro). Antes de 2010, menos de 40% das compras são verificadas.
- Vi que o split oficial por timestamp (conferido no site: `t1 = 1628643414042` = 2021-08-11, `t2 = 1658002729837` = 2022-07-16) dá 3,9 M reviews de treino, 349 mil de validação e 370 mil de teste.
  → **Precisamos decidir** entre o split oficial e um corte próprio. A sugestão é o oficial, por ser reprodutível e compatível com o BLaIR. *(seção 2)*

- Vi no gráfico mensal (UTC) que as reviews caem de 38,2 mil (mar/2023) para 24,3 mil (abr), 14,5 mil (mai), 9,7 mil (jun), 8,3 mil (jul) e 5,5 mil (ago). Set/2023 tem 358 (mês incompleto). Em 2022 o volume é estável, entre 26 e 45 mil por mês.
  → Provavelmente é efeito do fim da coleta e não uma queda real. Os últimos meses do teste são esparsos. **Precisamos decidir** se cortamos o teste antes (ex.: até mar/2023) e registrar isso como ameaça à validade. *(seções 2, 7)*
- Nota técnica: os timestamps estão em UTC. Agrupar por mês com `to_timestamp` usa o fuso local (-03) e desloca algumas horas entre meses. Usar `make_timestamp(t * 1000)` para agrupar em UTC.

### Cold start (consulta complementar, split oficial)
- Vi que **só 22% das reviews do teste são de usuários que existiam no treino** (17% entre jogos).
  → Reforça o enquadramento de busca: recomendação por histórico não teria o que usar para ~78% dos casos. *(seções 1, 2)*
- Vi que **48% dos itens avaliados no teste não existiam no treino**. Só 54% das reviews do teste são de itens conhecidos.
  → Um modelo só comportamental não tem vetor para metade dos itens, mas um embedding de texto tem. **Precisamos** separar os resultados por item antigo/novo. É um benefício explicável do neural. *(seções 5, 6)*

### Recorte só de jogos (consulta complementar)
- Vi que com `categories[-1] = 'Games'` ficam 46,5 mil itens, 1,5 M reviews e 918 mil usuários. Só **16,4% dos itens estão sem descrição** (contra 37,7% no geral) e 9% têm só o título (contra 19,2%). Notas, concentração (top 1% = 37,6%) e esparsidade (75% dos usuários com 1 review) ficam parecidas com o catálogo inteiro.
  → O recorte melhora muito a qualidade do texto sem distorcer o resto. Sugere filtrar só jogos (decisão 2). *(seções 1, 2)*

### Medições para fechar as decisões (2026-11-12, noite)
- Vi que **30,7% dos jogos avaliados no teste não existiam no treino** (8.898 itens no teste). No catálogo completo eram 48%.
  → O cold start de itens também existe só entre jogos, mas é menor. *(seções 5, 6)*
- Vi que, das 46.260 reviews de jogos no teste, 49,3% têm 100 caracteres ou mais (22.787), 69,8% têm 50 ou mais e 28,3% têm 200 ou mais. Entre as de 100 caracteres ou mais, 64,6% têm nota ≥ 4 e 26,8% têm nota ≤ 2.
  → Com o filtro de 100 caracteres e nota ≥ 4, sobram cerca de 14,7 mil consultas de teste. *(seção 2)*
- Vi que **só 1,9% das reviews de teste citam o título completo do jogo** (3,6% entre as de 100 caracteres ou mais). O título foi limpo: minúsculo, sem sufixo de plataforma e sem pontuação. É um **limite inferior**, porque menções parciais ("loved Fallout") não entram na conta.
  → O risco de casamento trivial do título é menor do que o temido, mas existe. Reportar o resultado com e sem essas consultas. *(seção 7)*
- Vi no código oficial do BLaIR (`blair/sample_pretraining_data.py`) que o pré-treino usa ~10% dos pares (review, metadados) de todas as categorias e **descarta reviews com timestamp ≥ 1628643414042 (t1)**.
  → Com o split oficial, o BLaIR não viu nenhuma review da validação nem do teste. Ressalva: os metadados dos itens são um retrato de 2023. *(seções 2, 7)*
- Vi no paper do BLaIR que o Amazon-C4 usou reviews **nota 5 com ≥ 100 caracteres**, reescritas pelo ChatGPT como consultas e sem o nome do produto. O item avaliado é o alvo.
  → É uma referência metodológica direta para o nosso filtro de consultas. *(seções 2, 3)*

### Risco identificado (a medir)
- Vi reviews que citam o nome do jogo no texto.
  → **Precisamos medir** quantas fazem isso. Se forem muitas, usar a review como consulta infla TF-IDF e neural (casamento trivial do título). *(seção 7)*

### Tipo de item
- Vi que o último nível da categoria "Games" tem 46,5 mil itens e 1,5 M reviews, **só ~33% das reviews**. O resto é headset, mouse, teclado, controle, console, case... Há 12,6 mil itens sem categoria e `main_category` inclui "Computers", "All Electronics" etc. Na amostra apareceu até um produto anticaspa.
  → **Precisamos decidir** se filtramos só jogos (decisão 2). Se sim, o filtro por `categories[-1] = 'Games'` parece viável, mas é preciso decidir o que fazer com os itens sem categoria. *(seções 1, 2)*

### Texto
- Vi que 0% dos itens está sem título, **37,7% está sem descrição**, 28,8% sem features e **19,2% tem só o título**.
  → **Precisamos decidir** o texto que representa o item (decisão 5). Title + features + description, com fallback para só o título? *(seção 3)*
- Vi que nas reviews a mediana é de 129 caracteres e **25,9% têm menos de 50 caracteres** ("Great game!"). Muitas falam de entrega ou preço, não do produto.
  → Se a review for a consulta, **precisamos decidir** um filtro por tamanho mínimo. *(seções 2, 3)*

### Integridade
- Vi que todas as reviews têm item nos metadados (0 órfãs), que há **57.967 pares usuário-item repetidos** e 167 mil `asin` para 137 mil `parent_asin` (variantes).
  → Deduplicar os pares usuário-item antes do split. Isso evita que o mesmo par apareça em treino e teste (vazamento). Usar `parent_asin` como identificador do item. *(seções 2, 7)*

## 2026-11-13 — Comentários da professora no Documento de Escopo

A professora deixou 4 comentários no Google Doc "01 - Documento de Escopo". Cada item abaixo é um comentário.
Fonte dos números: `scripts/consultas_comentarios_professora.py` e `scripts/consulta_mudanca_notas.py` (base completa).

### Comentário 1 — "Contextualização do dataset?"
- Vi que a seção "Definição do dataset" tem só o link.
  → **Decidimos** contextualizar: Amazon Reviews 2023 (McAuley Lab, UCSD) tem 571,54 M reviews, 54,51 M usuários e 48,19 M itens em 33 categorias, de mai/1996 a set/2023 (números do site oficial). O recorte Video Games tem 4,6 M reviews, 2,8 M usuários e 137,2 mil itens. O dataset saiu com o paper do BLaIR (Hou et al., 2024, "Bridging Language and Items for Retrieval and Recommendation"). Serve à pergunta base porque tem catálogo grande, texto dos itens e das reviews, e timestamp para a divisão temporal. *(seções 1, 2)*

### Comentário 2 — "12,7% de nota 1 é uma porcentagem considerável, o que avaliar disso?"
- Vi que **68% das notas 1 são de acessórios e hardware**. A taxa de nota 1 é 11,2% nos jogos, 13,4% nos demais itens com categoria e chega a 19% em controles.
  → O filtro "só jogos" já tira a maior parte das notas 1. É mais um argumento para a decisão de escopo. *(seção 2)*
- Vi que nos jogos a nota 1 é **10,8% no treino, 17,2% na validação e 16,0% no teste**. A alta é geral: em validação + teste, itens que já existiam no treino têm 16,8% e itens novos têm 16,4%.
  → A distribuição das notas muda entre os períodos. Registrar como ameaça à validade. Ajustar parâmetros na validação, que se parece com o teste, e não no treino. Uma divisão aleatória esconderia essa mudança. *(seções 2, 7)*
- Vi que, nos 978 jogos com 10 ou mais reviews em cada período, a correlação de Spearman entre a nota média do treino e a de validação + teste é **0,55** (nota média 4,14 → 3,99).
  → A nota média histórica prevê mal a nota futura. **Precisamos decidir** se ela entra no ranqueamento. Proposta: comparar o ranqueamento com e sem esse sinal na validação. *(seções 3, 6)*
- Vi que menções a código digital e conta **não** explicam a alta: nota 1 com essas palavras vai de 2,2% para 2,8% das reviews, e o resto vai de 8,7% para 13,8%. *(Correção: uma leitura anterior sugeria que explicavam.)* A causa da alta não foi identificada.
- Vi que no pool de consultas (jogos, teste, 100 caracteres ou mais) **20,0% das reviews são nota 1** (4.563 de 22.787).
  → **Proposta, a confirmar:** manter consultas com nota ≥ 4 e rodar as de nota 1 como teste de sensibilidade. Se o modelo acerta igual com nota 1 e nota 5, ele casa descrição e não gosto. *(seções 2, 6, 7)*
- Limite: os assuntos das reviews foram contados por palavras-chave. Servem de indício, não de medição exata.

### Comentário 3 — "e por que não classificar [os 12,6 mil itens sem categoria]?"
- Vi que os 12.637 itens sem categoria somam **138 mil reviews (3,0%)** e 8.297 reviews no teste. 57,1% deles têm só o título. Todos têm `main_category = 'Video Games'`.
- Vi que o campo `details."Type of item"` não serve de rótulo: "Video Game" aparece em 25,5 mil jogos e em 19,3 mil não jogos.
  → **Precisamos decidir** se classificamos esses itens como jogo ou não jogo. O impacto no catálogo é pequeno, então a proposta é classificar só se a acurácia medida nos itens com categoria for alta, e reportar o resultado com e sem eles. *(seções 2, 7)*
- Vi no teste de viabilidade (`scripts/teste_classificacao_jogo.py`: 600 itens com categoria, 300 jogos e 300 não jogos, só o título) que o **GLiNER zero-shot acerta 63,5% (small) e 69,5% (medium)** e só reconhece 31% e 44% dos jogos. Um **k-NN (k=10) sobre embeddings MiniLM**, com 20 mil títulos rotulados, **acerta 94,2%**. Em CPU: 95 a 180 ms por item no GLiNER contra 7,7 ms no k-NN.
  → O GLiNER, do jeito testado, **não é viável** para esta tarefa. Ele é um modelo de extração de entidades (NER) e não vê "Undertale - Playstation 4" como um jogo. O k-NN passa do limite de 90%. Limites do teste: uma única configuração do GLiNER (4 rótulos, limiar 0,1, sem fine-tuning), amostra de 600 e gabarito vindo da categoria da Amazon, que tem ruído. *(seções 2, 7)*
- Risco: se o classificador for um k-NN com o mesmo modelo de embedding comparado na busca, os itens incluídos favorecem esse modelo. Preferir um classificador independente. *(seção 7)*
- *(19/11, `scripts/consulta_impacto_semcat.py`)* Vi que os "3,0%" se referem ao dataset inteiro. **Em relação ao recorte de jogos**, os itens sem categoria têm 8.297 reviews no teste (contra 46.260 dos jogos), **3.135 consultas no pool** (≥ 100 caracteres, nota ≥ 4; contra 14.726) e 1.721 itens avaliados no teste (contra 8.898). Ou seja: se todos fossem jogos, aumentariam o pool de consultas em até **21%**. A fração de jogos entre eles ainda não foi medida, então isso é um teto.
- Vi que esses itens se concentram em anos recentes: 2020–2022 têm 28,4% das reviews deles, contra 14,5% nos jogos. Por isso pesam mais no teste do que no treino. E 57,1% deles têm só o título (contra 9,0% nos jogos).
  → Descartá-los não é neutro. O teste poderia perder justamente itens recentes e com pouco texto, que são os mais difíceis para os modelos de texto. **Precisamos** medir a fração de jogos entre eles (rodar o classificador nos 12,6 mil). *(seções 2, 7)*
- *(19/11, `scripts/classificacao_semcat.py`)* Vi que **TF-IDF de n-gramas de caracteres + regressão logística** sobre o título acerta **95,2%** nos mesmos 600 itens (sensibilidade 95,3%, especificidade 95,0%), acima do k-NN com MiniLM (94,2%). Não usa nenhum modelo de embedding da comparação. Vários "erros" são ruído do gabarito: "DNF Duel - PlayStation 5" e "NHL 15 - PlayStation 4" estão sem a categoria Games, e "ROLI Lightpad Block" está com ela.
  → **Decidimos** usar esse classificador para os itens sem categoria, porque resolve o risco de favorecer o MiniLM. Ameaça à validade: o próprio gabarito da Amazon tem ruído. *(seções 2, 7)*
- Vi que a margem de erro (IC 95%) da acurácia com 600 itens é de ±1,7 p.p. A diferença para o k-NN (1 p.p.) **não é significativa**: os dois empatam, e o critério de escolha é a independência dos modelos comparados. Vi também que 56 dos 600 títulos de teste aparecem idênticos no treino (variantes do mesmo produto), mas sem eles a acurácia continua 95,2%. Esse vazamento não infla o resultado.
- Vi que a validação usa um teste 50/50, mas entre os itens sem categoria só ~28% são jogos. Com essa proporção, a precisão esperada entre os previstos como jogo cai para **~88%**: dos 3.776, cerca de 460 devem ser não jogos, e uns 160 jogos ficam de fora. Também não se sabe se a acurácia se transfere, porque os itens sem categoria são diferentes (57% só com título, mais recentes). Uma amostra de 30 conferida a olho teve 1 ou 2 erros.
  → Se quisermos um número confiável, rotular à mão ~100 itens sem categoria e medir a acurácia neles. Dado o impacto de ~3%, é opcional. *(seção 7)*
- *(19/11, `scripts/comparacao_classificadores.py`)* Vi a comparação de algoritmos num **teste grande** (24.805 itens rotulados, proporção natural de 36,8% de jogos, IC ±0,3 p.p.), além do teste de 600: TF-IDF palavra + regressão logística **93,3%**, TF-IDF char + SVM linear 93,2%, TF-IDF char + regressão logística 92,8%, Naive Bayes 91,6–92,2%, árvore de decisão 90,8%, TF-IDF char + k-NN 90,9%. Chutar sempre "não jogo" dá 63,2%. No mesmo arranjo de k-NN (k=10, 20 mil vizinhos), MiniLM fez 94,2% e TF-IDF 92,2% no teste de 600.
  → A acurácia real fica perto de **93%**, e não de 95%. O teste de 600 é pequeno demais para ordenar os modelos (o Naive Bayes vai de 1º no teste de 600 para 5º no grande). Os modelos lineares empatam na prática (diferença ≤ 0,5 p.p.). A regressão logística continua sendo uma boa escolha porque dá probabilidade, que é necessária para o limiar e para a correção da contagem. O embedding ajuda o k-NN, mas um modelo linear sobre TF-IDF com mais dados chega ao mesmo nível sem depender dos modelos comparados. *(seções 2, 7)*
- Vi que os erros são **assimétricos**. No teste grande, com TF-IDF palavra + regressão logística e limiar 0,5: precisão 88,0%, recall 94,7%, **1.179 falsos positivos contra 482 falsos negativos**. Com a proporção de jogos dos itens sem categoria (~28%), a precisão esperada cai para ~83%. Subir o limiar troca um erro pelo outro: com 0,8, a precisão vai a 91,9% e o recall cai a 78,3%. A acurácia escondia esse desequilíbrio.
- *(`scripts/inspecao_erros_classificador.py`)* Vi que **a maior parte dos falsos positivos são jogos de verdade** (Civilization, Borderlands 3, Asteroids, Rugby 18 PS4) com a categoria incompleta: o caminho para na plataforma ("Video Games > PC", "> PlayStation 4", "> Legacy Systems > ... > Nintendo DS") e não tem o nível "Games". Outros estão em categorias de jogo com outro nome ("Downloadable Content", "Value Games Under $20", "Game Genre of the Month"). Entre os falsos negativos há o erro inverso: consoles, bonecos e mochila com a folha "Games".
  → O erro está no **gabarito**, não só no classificador. A precisão real é maior que a medida. *(seção 7)*
- *(`scripts/consulta_categoria_incompleta.py`)* Vi que **5.709 itens têm categoria incompleta** (o caminho deles é pai de um caminho que termina em "Games"). Eles somam 225 mil reviews e **4.170 consultas no pool do teste (+28% sobre as 14.726 dos jogos)**. Nem todos são jogos: o caminho "PlayStation 4" também tem consoles.
  → **O filtro `categories[-1] = 'Games'` deixa de fora jogos de verdade**, e em volume maior que o dos itens sem categoria (452 consultas). **Precisamos decidir** (decisão 2) redefinir o recorte em três grupos: claramente jogo (folha "Games"), claramente não jogo (folhas de acessório e hardware) e ambíguo (sem categoria, categoria incompleta, categorias de jogo com outro nome). O classificador seria treinado só com os grupos claros e aplicado ao ambíguo. *(seções 2, 7)*
- *(19/11, revisão da decisão)* Vi que incluir os itens ambíguos exigiria definir à mão quais folhas são de acessório, treinar de novo e aceitar que entrem não jogos (falsos positivos). Tudo isso para ganhar consultas de que não precisamos: o pool atual já tem 14.726. Além disso, todos os métodos comparados (popularidade, TF-IDF, neural, Flat, ANN) usam o mesmo catálogo. Um catálogo menor, mas limpo, não favorece nenhum deles.
  → **Decidimos (confirmado em 19/11)** manter o filtro `categories[-1] = 'Games'` e **excluir** os itens sem categoria e os de categoria incompleta. Isso **substitui** a decisão anterior de incluir os 3,8 mil itens classificados. A classificação fica como evidência para justificar a exclusão: medimos quantos jogos ficam de fora e quanto isso pesa. Na seção 7, o limite é o seguinte: o catálogo é "o que a Amazon categorizou como jogo" e deixa de fora cerca de 3,8 mil itens sem categoria e parte dos 5,7 mil de categoria incompleta (mais PC e consoles antigos). *(seções 2, 7)*
- Vi que **29,9% dos itens sem categoria foram previstos como jogo** (3.776 de 12.636), ou 27,5% depois de corrigir pela taxa de erro. 722 itens ficam na faixa de dúvida (probabilidade entre 0,4 e 0,6). Esses jogos contribuem com só **452 consultas** para o pool do teste (213 itens), **+3,1%** sobre as 14.726 dos jogos com categoria. As outras 2.683 consultas dos itens sem categoria são de acessórios.
  → O teto de +21% medido antes não se confirma: a maior parte dos itens sem categoria é acessório. Incluir os jogos classificados aumenta o catálogo em ~8% (46,5 mil → ~50,3 mil) e o pool de consultas em ~3%. *(Superado em 19/11: a decisão final é **excluir**, ver o registro acima. Este item ficou como histórico: a proposta anterior era incluí-los e reportar com e sem eles.)* *(seções 2, 7)*

### Comentário 4 — "não seria interessante exibir os links?"
- Vi que a decisão "texto que representa o item" só tratava da entrada do modelo (título + features + descrição) e não dizia o que a saída mostra.
  → **Decidimos** que a saída da recomendação mostra, para cada item, o título e o **link do produto**, montado a partir do `parent_asin` (`https://www.amazon.com/dp/{parent_asin}`). O link não entra no texto vetorizado: ele é só exibição. A conferir: se o link abre para itens antigos ou descontinuados. *(seção 3 e demo)*

## 2026-11-19 — Caso de uso: plataforma própria (comentário da professora)

### Comentário 5 — "integrar ao site original ou plataforma à parte?"
- Vi o comentário da professora perguntando se o recomendador seria integrado ao site do repositório original ou se seria uma plataforma à parte que reaproveita as informações do dataset. O diário não tinha decisão sobre isso.
  → **Decidimos** (Matheus, 19/11): **plataforma própria**, com front-end nosso, usando o catálogo de jogos do Amazon Reviews 2023 como base de dados. O foco é a **busca** (texto → jogos), sem perfil de usuário. O link de cada jogo continua apontando para a Amazon (comentário 4), só para exibição. *(seções 1, 7)*
- Consequências a tratar:
  - O front-end não entra na fase de exploração. É só uma demo para mostrar os resultados, e o produto final continua sendo o estudo comparativo. **Confirmar com a professora** se a demo vale nota e qual o nível de acabamento esperado.
  - Na seção 7, o teste A/B passa a ser **proposto**, não executado: não temos usuários reais, então descrevemos como seria (busca de referência contra busca neural) e quais métricas de negócio observar.
  - Na seção 1, descrever o usuário como visitante de uma plataforma de descoberta de jogos, que digita o que procura em texto livre.
  - A professora também pediu fluxogramas: o fluxo da plataforma (consulta → vetorização → busca → ranking → resposta) entra na arquitetura.

## 2026-11-20 — Fechamento de relevância e corte do teste

- Vi que o pool de consultas de jogos (teste, 100 caracteres ou mais, nota ≥ 4) tem **14.726 consultas** em 4.300 itens com o teste completo, e **12.227 consultas** em 3.740 itens com o teste até março/2023 (38.448 reviews de jogos no teste, contra 46.260). O corte tira 2.499 consultas (17%). *(`scripts/consulta_corte_marco.py`)*
  → **Decidimos** encerrar o teste em março/2023, porque o volume mensal cai de 38,2 mil (mar) para 5,5 mil (ago), provavelmente pelo fim da coleta. As 12.227 consultas passam a ser o número de referência. Os 14.726 do diário anterior valem para o teste completo. *(seções 2, 7)*
- **Decidimos** usar só avaliações de **nota 4 e 5** como consulta. O teste de sensibilidade com nota 1 (e com nota 5) foi descartado. O Quadro "Decisões em aberto" do Documento de Escopo agora diz "Notas 1 a 3 não são usadas como consulta". *(seção 2)*
- Seção "Dados, definição de relevância e divisão temporal" reescrita em versão enxuta: 595 palavras de corpo, contra 1.814 antes. Aplicada no Google Doc (seção 4) e em `docs/relatorio/02-dados.md` (2.3 a 2.7).
- Capa inserida no Documento de Escopo (UNITINS, Sistemas de Informação, Palmas, 2026, com a dupla e a professora). Tabela "Decisões em aberto" (Quadro 1) e a subseção 3.12 removidas do Docs: as decisões estão nas subseções 4.1 a 4.5. A decisão de plataforma própria, que só estava na tabela, passou para a 4.5. Sumário: inserir pelo Google Docs (Inserir > Índice), pois a API não cria.

## 2026-11-26 — Pares usuário-jogo repetidos

- Vi (`scripts/consulta_pares_repetidos.py`, base completa) que **21.257 pares usuário-jogo** (1,4% de 1.477.509) têm mais de uma linha, e 104 deles cruzam treino, validação ou teste. Em 14.532 a cópia é exata (texto, nota e data); em 1.382 muda só a data (1.381 entre variantes diferentes, mediana de cerca de 50 s); em 33 o texto é igual e a nota muda; **5.310 têm textos diferentes**, todos de `asin` diferentes, 1.350 com nota diferente e 2.121 com 30 dias ou mais de intervalo.
- Vi o efeito nas consultas de teste: 12.227 sem deduplicar, **12.085 removendo só texto repetido** e 12.008 mantendo só a primeira avaliação do par.
  → **Decidimos** (Matheus, 26/11) remover só o texto repetido por `(user_id, parent_asin, text)`, mantendo o mais antigo, antes da divisão. **Substitui** a decisão de 12/11 de deduplicar por par. As consultas de referência passam a ser **12.085**. Limite: um par pode aparecer no treino e no teste com textos diferentes; rever a regra se houver recomendação por histórico ou ajuste fino com esses pares. *(seções 2, 7)*

## 2026-11-26 — Fundação do código (T00)

- Vi pouco espaço livre em disco (cerca de 7 GB na instalação) e que `sentence-transformers` traria PyTorch e bibliotecas CUDA.
  → **Decidimos** (Matheus, 26/11) não focar em embeddings por enquanto: `requirements.txt` fica só com dependências de CPU e as neurais vão para `requirements-neural.txt`, sem instalar. *(seção 3)*
- Vi que o contrato dos vetores não nomeava a coluna dos arquivos de IDs.
  → **Decidimos** usar a coluna `id` em `vetores/*_ids.parquet`, para catálogo e consultas. **Precisamos** avisar o Italo. *(seções 3, 4)*

## 2026-11-26 — Arquivos base (T01), `python -m src.dados.gerar`

- Vi que o pipeline reproduz o catálogo (**46.533 jogos**) e as consultas de teste (**12.227** antes e **12.085** depois da deduplicação). A validação tem **14.595** consultas. Uma segunda geração produziu arquivos idênticos. *(seção 2)*
- Vi que os jogos sem review no treino são **32,2% dos jogos do teste** (1.205 de 3.740), mas **52,1% das consultas** (6.299). Na validação: 19,1% dos jogos e 36,9% das consultas.
  → **Precisamos** reportar o segmento de item novo com destaque. A popularidade, que só conhece itens do treino, não acerta nenhuma dessas consultas. *(seções 2, 5, 6)*
- Vi que **2,72%** das consultas de teste (329) citam o título limpo, e **1,58%** das reviews do teste completo, contra os 1,9% medidos antes (script original fora do repositório; a nota da T01 atribui a diferença a sufixos preservados no título).
  → **Precisamos** atualizar o número na seção 2 do relatório. *(seções 2, 7)*
- Vi marcas HTML (`<br />`) em **2.228 das 12.085** consultas de teste e em 2.802 das 14.595 de validação; no catálogo, 61 textos têm alguma marca HTML.
  → **Precisamos decidir** se o texto é limpo antes dos motores e antes de enviar os arquivos ao Italo. *(seções 2, 3)*
- Vi itens que não são jogos com a categoria `Games` (capas, películas, console).
  → **Decidimos** manter o filtro e registrar como ruído do catálogo. *(seção 7)*

## 2026-11-26 — Métricas (T03), `python -m src.avaliacao.avaliar`

- Vi que a novidade fica indefinida para item sem review no treino.
  → Adotou-se suavização de Laplace: p(i) = (n + 1) / (T + N). A diversidade usa vetores TF-IDF do catálogo, independentes dos modelos comparados. *(seção 5)*
- Vi, em teste de sanidade com ranking **sorteado** sobre a validação real (não é resultado do experimento), Recall@100 de 0,19% [0,12%; 0,27%], compatível com o acaso esperado de 0,21%. A avaliação levou 18 s, com pico de 854 MB.
  → A avaliação cabe nesta máquina. *(seção 5)*
- Vi que o 5º jogo mais popular no treino é "American Sniper: The Autobiography...", um título de livro (5.974 reviews), com categoria `Games` (`popularidade.parquet` cruzado com o catálogo).
  → **Precisamos** conferir o item e citá-lo como exemplo de ruído do catálogo, que afeta o baseline de popularidade. *(seção 7)*

## 2026-11-26 — Limpeza de HTML e métricas principais

- Vi marcas HTML nos textos das consultas e do catálogo.
  → **Decidimos** (Matheus, 26/11) limpar as marcas nos textos do catálogo e das consultas, depois da deduplicação e do filtro de 100 caracteres, para não mudar o conjunto de consultas. *(seções 2, 3)*
- Vi que é preciso fixar a régua antes dos primeiros resultados.
  → **Decidimos** (Matheus, 26/11), por enquanto, **Recall@100** (geração de candidatos) e **NDCG@10** (ranking) como métricas principais; as demais são de apoio. Uma troca só com justificativa registrada e antes de olhar o teste. *(seções 5, 7)*

## 2026-11-26 — Resultado da limpeza de HTML (conferido na integração)

- Vi, comparando os arquivos antes e depois, que só mudaram `titulo` (79 itens), `texto` do catálogo (5.009) e das consultas (4.620 na validação, 3.680 no teste). Parte das mudanças é só normalização de espaços. IDs, contagens, segmentos e popularidade ficaram iguais. Sobrou 1 texto do catálogo com marca.
- Vi que **40 consultas de validação e 42 de teste** ficaram com menos de 100 caracteres depois da limpeza.
  → **Decidimos** mantê-las, pois o filtro vale sobre o texto original. Descrever assim na seção 2. *(seção 2)*

## 2026-11-26 — Itens que não são jogos no catálogo

- Vi, entre os 24 jogos mais populares no treino, um livro (`Wonder`, `main_category` Books), outro com título de livro (American Sniper, Buy a Kindle), um chocolate (Ferrero Rocher, Grocery) e um cartão de assinatura do Xbox LIVE. Todos já vêm com `categories[-1] = Games` nos metadados brutos. No catálogo, 8.034 de 46.533 itens têm `main_category` diferente de `Video Games` ou nula, e entre eles há jogos de verdade (The Sims 3, Call of Duty 4, Wii Sports).
  → **Precisamos decidir** se mantemos o catálogo e declaramos o ruído ou se filtramos. Um filtro por `main_category` removeria jogos reais e 2.517 das 12.085 consultas de teste. *(seções 2, 5, 7)*

## 2026-11-26 — Baselines na validação (T02), 14.595 consultas

- Conferido na integração (resultados idênticos ao regerar). Recall@100 e NDCG@10: popularidade **0,0597 / 0,0053**; TF-IDF **0,3444 / 0,0903**; BM25 **0,2631 / 0,0930**. Teste não avaliado.
- Vi que o TF-IDF supera o BM25 em Recall@100 (intervalos sem sobreposição). No NDCG@10, a diferença pareada BM25 − TF-IDF é 0,0027, IC 95% [−0,0004; 0,0060].
  → Pelo NDCG@10 **não dá para dizer** qual dos dois ordena melhor. *(seções 5, 6)*
- Vi que citar o título eleva o Recall@100 do TF-IDF de 0,3283 para 0,8421 (456 consultas com título).
  → **Precisamos** medir o modo "sem cola" (T09). *(seção 7)*
- Vi que a popularidade vale 0 em item novo, e que nos métodos léxicos o item novo tem Recall@100 maior que o conhecido. A nota da T02 associa isso a descrições maiores e mais citações do título; é associação, não causa demonstrada. *(seções 5, 6)*
- Vi que a melhor combinação do BM25 está na **borda da grade** (maior `k1` = 1,5 e maior `b` = 0,75).
  → **Precisamos decidir** se ampliamos a grade na validação, antes de olhar o teste, para não subestimar o BM25. *(seções 3, 7)*
- Marcação de itens suspeitos: **decidimos** (Matheus, 26/11) sinalizar sem remover e declarar a limitação. *(seção 7)*

## 2026-11-26 — Itens suspeitos marcados (T13), `python -m src.dados.suspeitos --relatorio-validacao`

- Foram marcados **792 de 46.533 itens** (787 por regra em 20 categorias e 5 manuais), sem alterar catálogo nem consultas. A amostra das categorias incluídas (semente 42, conferida pelo agente, não pela dupla) teve 33 jogos reais em 249 itens. O limiar de inclusão não foi uniforme entre categorias, e a marcação é incompleta. *(seção 7)*
- Vi, na validação, **604 consultas (4,14%)** com gabarito suspeito. Fração de posições suspeitas no top 10 / top 100: popularidade 10,00% / 7,00%; TF-IDF 4,19% / 3,18%; BM25 **13,03% / 7,34%**. *(seções 5, 7)*
- Vi que os suspeitos mais frequentes no top 10 do BM25 são livros com textos de 11 mil a 20 mil caracteres (mediana do catálogo: 865).
  → Hipótese: textos longos atraem as consultas longas no BM25. **Precisamos** testar ao ampliar a grade de `b`. *(seções 6, 7)*
- **Precisamos decidir** quatro casos duvidosos (consoles ou sensores com jogo incluído e um estojo com descrição de jogo), listados em `notas/T13.md`. *(seção 7)*

## 2026-11-26 — Revisão da leitura dos baselines (validação)

- Vi que a diversidade (`IndiceDiversidadeTFIDF`, em `src/avaliacao/metricas.py`) usa vetores TF-IDF do catálogo, a mesma família do baseline TF-IDF. A nota de 26/11 que a descreve como independente dos modelos comparados não vale para esse baseline (unigramas na métrica, uni e bigramas no motor).
  → **Precisamos decidir** se declaramos o viés (listas léxicas parecidas contam como pouco diversas) ou se trocamos a representação usada na métrica. *(seções 5, 7)*
- Vi que o TF-IDF testado usa uni e bigramas e o BM25 foi implementado com outra tokenização (`bm25s`), sem bigramas.
  → A diferença de Recall@100 compara as duas **configurações**, não só as duas fórmulas. Descrever assim. *(seções 3, 6)*
- Vi que a lista de stopwords do BM25 (`bm25s`, `"en"`) tem **33 palavras** e a do TF-IDF (scikit-learn, `"english"`) tem **318**. No BM25, palavras como "really", "very", "my" e "all" continuam na consulta. Vi também que a nota da T02 atribui a vantagem do TF-IDF no Recall@100 a causas que **não foram testadas**; a falta de normalização pelo tamanho da consulta, citada lá, não muda a ordem dos itens dentro de uma consulta.
  → **Precisamos decidir** se testamos, na validação, o BM25 com a mesma lista de stopwords e com grade maior, antes de explicar a diferença. *(seções 3, 6, 7)*
- Vi, na grade da T02, que o TF-IDF **sem bigramas** (T1, unigramas e `min_df=1`) tem Recall@100 de 0,3346, contra 0,3444 com bigramas e 0,2631 do melhor BM25.
  → Os bigramas explicam pouco (cerca de 1 ponto) da diferença de cerca de 8 pontos. Priorizar stopwords, peso dos termos da consulta e grade do BM25. *(seções 3, 6)*

## 2026-11-26 — Dificuldade: o `parent_asin` agrupa versões diferentes do produto

**O problema.** Cada versão vendida na Amazon (plataforma, edição) tem um código próprio, o `asin`. Versões relacionadas dividem um código de grupo, o `parent_asin`. As reviews trazem os dois; o arquivo de metadados tem um registro por `parent_asin`, com um único título, preço e conjunto de imagens. Nosso catálogo usa o `parent_asin` como item.

**Como percebemos.** Na loja da demo, "Ver produto" do popular #3 ("Fallout 4 - Xbox One", `B07YBWT3PK`) abriu na Amazon "Fallout 4 Game of The Year Edition - PlayStation 4". O link é `amazon.com/dp/{parent_asin}`.

- Vi que esse pai reúne **36 `asin`** em 7.202 reviews brutas. Pelo texto das reviews (inferência; os metadados não descrevem os filhos), os maiores parecem ser: `B00YQ2KCWO` PS4 (2.026), `B00YQ1NOPM` Xbox One (1.682), `B00YQ2MM2M` PC (969), `B074NGD393` edição GOTY de PS4 (416). O título do grupo diz "Xbox One", mas o filho mais avaliado parece ser o de PS4.
- Vi que **3.441 dos 46.533 jogos do catálogo (7,4%)** têm mais de um `asin` nas reviews (46.528 têm alguma review) e concentram **745.944 de 1.502.718 reviews brutas (49,6%)**; entre os 100 mais populares, são **82**.
  → Nosso item é o **produto-pai**, não a versão do título. Consequências: (1) uma review de PC ou PS4 usada como consulta tem como gabarito o item exibido como "Xbox One"; (2) a popularidade soma todas as versões; (3) o texto do item, usado por BM25 e neural, pode citar só uma das plataformas, o que pode atrapalhar consultas que citam outra (hipótese não testada). *(seções 2, 7)*
  → O contrato de dados segue em `parent_asin`. **Precisamos** declarar a limitação e **decidir** o destino do link na demo. *(seções 2, 7)*

## 2026-11-26 — Ajuste do BM25 (`python -m scripts.tuning_bm25`), só validação

Busca em grade em etapas; metade mais antiga da validação (A) escolhe, a mais recente (B) confirma. Tabela completa em `docs/notas/tuning_bm25.csv`. Resultados oficiais **não** alterados; teste não lido.

- Vi, na metade A, Recall@100 / NDCG@10 de: base 0,2618 / 0,0897; com as 318 stopwords 0,3274 / 0,1172; com `k1` = 4 (`b` = 0,75, dentro da grade) 0,3512 / 0,1241; com a palavra da consulta pesada por contagem × IDF 0,3759 / 0,1302.
  → A maior parte do ganho vem das stopwords. O peso por IDF na consulta é uma **variante** do BM25 padrão e deve ser descrito assim. *(seções 3, 6)*
- Vi, na metade B, BM25 ajustado com Recall@100 0,3790 e NDCG@10 0,1273, contra 0,2645 / 0,0964 do original e 0,3475 / 0,0873 do TF-IDF. Diferenças pareadas (IC 95%) contra o TF-IDF: +0,0315 [0,0263; 0,0374] e +0,0400 [0,0358; 0,0442].
  → O ganho se mantém fora das consultas usadas na escolha. A vantagem do TF-IDF no Recall@100 era efeito da configuração. **Precisamos decidir** se o ajuste vira o BM25 oficial e se o TF-IDF ganha uma rodada extra, por justiça. *(seções 3, 5, 7)*
- Vi, na validação inteira, posições suspeitas no top 10 caírem de 13,03% para 4,13% sem mudar `b`.
  → A hipótese de que `b` baixo explicava os livros longos não se sustenta; a causa provável (stopwords ou peso da consulta) não foi isolada. *(seções 6, 7)*
- Limite: a etapa 3 não repetiu a grade; o melhor `k1` pode mudar com o novo peso. *(seção 7)*

## 2026-11-26 — Detalhes do jogo e explicação léxica (T14)

- Vi que o link para a Amazon podia abrir outra versão do produto. → **Decidimos** substituí-lo por uma página interna (`/jogo/{parent_asin}`) com metadados e a contribuição de cada termo no TF-IDF e no BM25. A soma das contribuições bate com o score do motor (testado). *(seções 3, 6)*
- Vi que `call` é stopword na lista do scikit-learn, o que reduzia "call of duty" a `duty` no TF-IDF. → Com o ajuste final, o BM25 passou a usar a mesma lista e também descarta `call`; ver "Ajuste final adotado". *(seções 3, 7)*
- Vi que a explicação por palavra vale só para os métodos léxicos. → Na tela, avisamos que ela não explica o ranking neural, híbrido ou de popularidade. *(seções 6, 7)*

## 2026-11-26 — Ajuste final adotado (BM25 e TF-IDF)

Ordem: nova grade do BM25, rodada extra do TF-IDF, extensão das bordas e adoção. Tabelas em `docs/notas/tuning_*.csv`; scripts em `scripts/tuning_*.py`. Todas as escolhas usaram só a metade A da validação.

- Vi, repetindo a grade com o peso contagem × IDF, que o melhor par passou a `k1` = 4 e `b` = 0,6; `b` menor (0,3 e 0,45) não melhorou.
  → **Decidimos** BM25: 318 stopwords, `k1` = 4, `b` = 0,6, termo da consulta pesado por contagem × IDF (variante do BM25 padrão). *(seção 3)*
- Vi no TF-IDF ganho com `min_df` = 1 e repetição logarítmica só na consulta; `max_df` quase não muda (0,3 venceu 0,5 pelo desempate).
  → **Decidimos** TF-IDF: 318 stopwords, uni e bigramas, `min_df` = 1, `max_df` = 0,3, `sublinear` só na consulta. *(seção 3)*
- Vi, na validação inteira, Recall@100 / NDCG@10: BM25 0,2631 / 0,0930 → **0,3808 / 0,1315**; TF-IDF 0,3444 / 0,0903 → **0,3600 / 0,0991**. Na metade B, BM25 − TF-IDF: +0,0226 [0,0169; 0,0285] e +0,0363 [0,0324; 0,0402].
  → O BM25 passa a ser o melhor baseline léxico nas duas métricas principais. **Substitui** os números e a leitura da T02. *(seções 5, 6)*
- Vi a fração de posições suspeitas no top 10 / top 100: TF-IDF 3,01% / 2,40%; BM25 4,59% / 3,31% (antes: 4,19% / 3,18% e 13,03% / 7,34%). *(seções 5, 7)*
- Vi que o TF-IDF ajustado tem 2,16 milhões de termos (antes 727 mil), constrói o índice em cerca de 19 a 33 s, e carregar os dois motores em sequência teve pico de 1,6 GB. Latência em 1.000 consultas uma a uma: BM25 1,2 ms e TF-IDF 1,5 ms (medição informal).
  → Considerar a memória na T12 (Docker); a latência oficial segue em script próprio. *(seções 4, 5)*
- Vi que a lista de 318 stopwords inclui palavras presentes em nomes de jogos, como "call" e "fire".
  → Limitação a declarar: "Call of Duty" é buscado como "duty". O ganho médio é positivo, mas casos assim não foram medidos. *(seção 7)*
- Limite: busca em etapas (não testa todas as combinações), poucas dezenas de configurações por método e validação reutilizada; o número independente é o do teste, ainda não avaliado. *(seção 7)*

## 2026-11-26 — Modo "sem cola" (T09, validação)

Fonte: `python -m src.avaliacao.sem_cola` e `notas/T09.md` (integrada no `main`; saídas reproduzidas e conferidas pelo coordenador).

- Vi que 456 das 14.595 consultas (3,12%) citam o título completo. Apagando o título, o Recall@100 nesse grupo cai de 0,888 para 0,386 no BM25 e de 0,897 para 0,360 no TF-IDF; o NDCG@10, de 0,411 para 0,136 e de 0,342 para 0,108. A popularidade (controle) não muda.
  → Nesse grupo, boa parte do acerto léxico depende do nome. **Decidimos** reportar como verificação de robustez. *(seções 5, 7)*
- Vi que na validação inteira o Recall@100 cai 1,6 ponto (BM25 0,381 → 0,365; TF-IDF 0,360 → 0,343) e a ordem entre os métodos não muda.
  → A citação do título infla pouco a média. O conjunto completo continua sendo a avaliação principal. *(seções 5, 7)*
- Vi menções parciais em 145 das 456 consultas após a remoção (31,8%). Em sentido contrário, apagar títulos formados por palavras comuns também retira descrição legítima (não medido).
  → **Precisamos** declarar as duas coisas: a queda é uma estimativa e não um limite estrito. *(seção 7)*
- **Precisamos** enviar `artefatos/sem_cola/consultas_val_sem_cola.parquet` ao Italo para medir o neural nas mesmas consultas. *(seções 5, 6)*

## 2026-11-26 — Revisão da seção 1

Fonte: consulta DuckDB sobre `raw/` (usuários com uma única linha de avaliação) e `src.busca.bm25` (exemplo `val_08279`).

- Vi que os **72,2%** de usuários com uma única avaliação são do recorte *Video Games* inteiro (2.766.656 usuários); entre os 917.760 que avaliaram jogos, **75,3%** têm uma única avaliação de jogo.
  → **Decidimos** justificar a busca textual com os 75% nas seções 1 e 2. O Documento de Escopo no Google Docs não foi conferido. *(seções 1, 2)*
- Vi que no exemplo `val_08279` o BM25 coloca o jogo relevante em 1º e o TF-IDF em 10º.
  → O quadro do exemplo virou a Figura 1 (`figuras/06_exemplo_consulta.tex`), que mostra só o BM25. O contraste com o TF-IDF fica como opção para a apresentação. *(seções 1, 3)*

## 2026-11-26 — Limites dos léxicos vistos ao desenhar a demo (validação)

Fonte: `PYTHONPATH=. python scripts/consulta_empates_e_cobertura_lexica.py`.

- Vi que em **8.717 das 14.595 consultas (59,7%)** nem o BM25 nem o TF-IDF trazem o jogo certo no top 100.
  → É o espaço que o neural e o híbrido podem ocupar. **Precisamos** medir quantas dessas consultas eles resolvem. *(seções 5, 6)*
- Vi o jogo certo com **score idêntico** ao de outro item em 195 dos 5.558 acertos no top 100 do BM25 (88 dos 3.045 no top 10) e em 116 dos 5.254 do TF-IDF (43 dos 2.410). Na demo, versões do mesmo jogo para plataformas diferentes aparecem empatadas (ex.: "My Time at Portia", Xbox One e PS4); não foi medido quantos empates são desse tipo.
  → A posição entre empatados depende do desempate, não do método. **Precisamos** declarar a limitação. *(seções 5, 7)*

## 2026-11-26 — Seção 1 no Google Docs

Fonte: documento "Amazontins - Projeto A2" (antigo Documento de Escopo).

- Enviada a seção 1, com os três [PENDENTE], no lugar de "2 Construção do documento"; "Definição do dataset" passou a ser a seção 2. A Figura 1 ficou como marcador amarelo. *(seção 1)*
- Vi que a seção 4 do Docs está atrás dos arquivos locais: 72% em vez de 75% (4.1), 12.227 consultas em vez de 12.085 (4.3), remoção dos 57.967 pares repetidos, quando só os textos repetidos são removidos (4.4), e link da Amazon na saída (4.5).
  → **Precisamos** atualizar o Docs, conferir as remissões "(ver seção N)" e a numeração das figuras. *(seções 1, 2)*
- *(26/11, atualização)* Seção 4 do Docs igualada à seção 2 local e figuras do Docs numeradas de 1 a 6. Recalculado em `raw/` (DuckDB, deduplicado por `(user_id, parent_asin, text)`): **80,8%** das avaliações de jogos do teste (até março/2023) vêm de usuários sem avaliação de jogo no treino (o valor anterior, 82,7%, era do teste completo sem deduplicar); nota 1 nos jogos de 10,8% / 17,1% / 16,2%; 307 mil avaliações no teste cortado (recorte completo).
  → **Precisamos** atualizar no Docs a tabela 7 e as subseções 3.10, 3.11 e 5, que ainda trazem valores da exploração (1,9% com título e pares repetidos não tratados). *(seções 2, 3, 7)*

## 2026-11-26 — Acabamento visual da demo

- Vi que os cards repetiam o título na descrição e mostravam código e score sem leitura para quem assiste.
  → **Decidimos** (Matheus, 26/11) redesenhar a loja: sem descrição, `parent_asin` e score no card; score vira barra relativa ao 1º resultado do mesmo método (não compara métodos) e cada resultado léxico mostra as 3 palavras de maior contribuição. *(seção 6, demo)*
- Vi, em medição informal após aquecimento (3 pedidos por método), a página de busca em cerca de 20 ms no BM25 e 140 ms no TF-IDF. As palavras por resultado são calculadas depois da busca e ficam fora do "Tempo da busca" exibido.
  → Esse tempo de página **não** vale como latência do motor; a oficial segue em script próprio. *(seção 4)*

## 2026-11-26 — Revisão e reorganização do Google Docs

- Vi erros e contradições no documento: pares repetidos descritos como não tratados, teste sem a data de corte nas tabelas, catálogo tratado como só de jogos e justificativa trocada para o ajuste na validação.
  → **Decidimos** (Matheus) corrigir, remover a antiga 3.11 e reunir as antigas seções 2, 3 e 4 em "2 Dados, definição de relevância e divisão temporal" (2.1 a 2.7); a antiga 5 virou a 3, com o modelo neural [PENDENTE]. As tabelas e figuras da exploração foram mantidas. *(seções 2, 3)*

## 2026-11-26 — Rascunho da seção 3

Fonte: `docs/notas/tuning_*.csv`, `artefatos/` e código em `src/busca/`.

- Vi que o texto dos jogos tem mediana de **141 palavras**, com **34,7%** acima de 200 e **12,8%** acima de 400; as consultas de validação têm mediana de **41 palavras** (contagem por espaços, não por *tokens*).
  → **Precisamos** que o Italo informe o limite de *tokens* e o tratamento de textos longos. *(seções 3, 7)*
- Vi que **43.009 de 46.533** jogos têm avaliação no treino; os outros 3.524 ficam no fim da lista de popularidade. *(seções 3, 5)*
- Vi que BM25 e TF-IDF devolvem menos de 100 jogos em **6 das 14.595** consultas de validação. *(seção 3)*
- Escrito o rascunho em `relatorio/03-metodos.md`, com modelo neural e híbrido marcados como [PENDENTE]. Enviado ao Google Docs ("Amazontins - Projeto A2") como seção 3, com Quadros 3 e 4 e Tabelas 10 e 11, no lugar dos três parágrafos anteriores.
- Vi, na busca web, os dados das quatro referências novas (autores, DOI, páginas) e que a versão atual do artigo do BGE-M3 se chama "M3-Embedding: Multi-Linguality...". → Referências atualizadas, com acesso em 26/11. *(seção 3)*
  → **Precisamos** revisar o texto em dupla, fazer o fluxograma e preencher o modelo neural e o híbrido. *(seção 3)*

## 2026-11-26 — Seção 3.6 (demo) e capturas

- Vi que as capturas em `figuras/web/` mostravam o nome antigo. → Refeitas com a demo atual (consulta *farming game with co-op multiplayer*, BM25). Escrita a 3.6 em `relatorio/03-metodos.md` e no Google Docs, como Figuras 7 a 9. *(seção 3)*
- Vi, no 3º resultado dessa consulta, a pontuação formada por *farming* (96%), *multiplayer* (cerca de 4%) e *game* (próximo de zero).
  → Serve de exemplo do peso de termos raros no BM25; é um único caso. *(seções 3, 6)*
- O conector do Docs não insere imagens locais. → **Precisamos** inserir as três figuras à mão nos marcadores amarelos. *(seção 3)*

## 27/11 — Reviews no texto do item

- Vimos, ao discutir em dupla, que a review é usada só como consulta e que descrição e review têm vocabulários diferentes (hipótese não testada). → **Decidimos** testar uma variante com título + *features* + descrição + até 10 reviews recentes do **treino** (100 caracteres ou mais), primeiro em TF-IDF e BM25, só na validação e com os parâmetros atuais. Reviews de validação e teste ficam fora (vazamento). É um experimento offline, **não** um teste A/B. *(seções 2, 3, 5, 7)*
- *(T15, `python -m src.dados.gerar_com_reviews` e `python -m src.avaliacao.com_reviews`; detalhes em `notas/T15.md`)* Vimos que, na validação e sem retunar, as reviews do treino elevam o Recall@100 do BM25 de **0,381 para 0,447** e o do TF-IDF de **0,360 para 0,424** (NDCG@10: 0,132 → 0,164 e 0,099 → 0,126). Em itens conhecidos o BM25 sobe de 0,353 para 0,468; em itens novos cai de 0,428 para 0,410. A novidade cai e a latência média do BM25 vai de 1,2 para 2,2 ms. → **Precisamos decidir** se a versão com reviews fica como resultado extra ou passa a ser adotada; itens novos são 52% das consultas de teste (36,9% na validação), o que tende a reduzir o ganho no teste. *(seções 3, 5, 6, 7)*
- *(conferência no arquivo bruto)* Vimos no Fallout 4 (Xbox One) 6.952 reviews no treino, 3.331 com 100 caracteres ou mais; entre as 10 mais recentes há texto sobre entrega, código de DLC e troca de produto. → **Decidimos** trocar a seleção para as **10 mais votadas** (`helpful_vote`), completando com as recentes. *(seções 2, 7)*
- *(medição em 27/11, 4 caracteres por token estimados)* Vimos que 47% das 849.526 reviews elegíveis têm voto e que as votadas são mais longas (mediana 494 contra 207 caracteres). Com 10 mais votadas inteiras, 17,9% dos jogos passariam de 2.048 tokens; com teto de 500 caracteres por review, 4,5%. → **Decidimos** teto de 500 caracteres, limite de 2.048 tokens no BGE-M3 e o mesmo texto para todos os métodos. Limitação: `helpful_vote` inclui votos dados depois do período de treino. *(seções 2, 3, 7)*
- **Decidimos** (dupla) o escopo: TF-IDF, BM25 e BGE-M3, cada um sem e com reviews. *(seções 3, 5)*
- *(T15b, `python -m src.dados.gerar_com_reviews` e `python -m src.avaliacao.com_reviews`; `notas/T15.md`)* Vimos, na validação, com as 10 mais votadas (teto de 500 caracteres): Recall@100 do BM25 de **0,381 para 0,449** e do TF-IDF de **0,360 para 0,428** (NDCG@10: 0,132 → 0,166 e 0,099 → 0,130). Em itens conhecidos o BM25 sobe de 0,353 para 0,471; em itens novos cai de 0,428 para 0,411. Contra as 10 recentes inteiras, o ganho geral é pouco maior (BM25 0,447 → 0,449; diferença não testada com IC). Recall@100 e NDCG@10 recalculados pela coordenação a partir dos resultados. → Catálogo em `artefatos/com_reviews_uteis/` (SHA-256 `5e9109b2…`) segue para o BGE-M3. *(seções 3, 5, 6, 7)*
- *(T16, aba "Comparar texto"; `python -m src.dados.segmentos`)* Vimos que juntar título, *features*, descrição e reviews reproduz exatamente os dois catálogos nos 46.533 jogos (conferido também pela coordenação). No Fallout 4 (Xbox One), as duas reviews mais votadas (776 e 287 votos, nota 1, set/2017) reclamam do código de DLC; uma cita a edição GOTY. → **Precisamos** declarar que `helpful_vote` traz reclamações sobre embalagem e edição, que não descrevem o jogo (um exemplo, sem medição da frequência). *(seções 2, 6, 7)*


## Teste qualitativo: consulta em português nos motores léxicos (29/11/2026)

- **Vi** que "jogo legal de fazenda com amigos" não traz jogo de fazenda no top 8 do BM25 nem do TF-IDF, com ou sem reviews: casam só `jogo`, `com`, `legal` (que em inglês é "jurídico", ex.: *Street Legal*) e `amigos` (ex.: *Velvet Assassin*, *Gourmania 3*). Em inglês ("fun farming game to play with friends"), o top 8 é de jogos de fazenda, com o score dominado por `farming` (no BM25, 94% ou mais do score nos resultados exibidos). → **Decidimos** apresentar os motores léxicos como dependentes do idioma e das palavras exatas; as reviews ampliam o vocabulário, mas não traduzem. Falta testar a mesma consulta no BGE-M3 (seções 6 e 7). É teste de uma consulta, não é métrica.

## Busca com a opção "com reviews" na loja (29/11/2026)

- **Vi** que, em "fun farming game to play with friends" (BM25), ligar as reviews leva *Farming Simulator 19 Platinum Edition (PS4)*, sem avaliações no treino, de #7 para #1. A explicação provável é a normalização por tamanho do BM25: o texto dele não muda, enquanto concorrentes com reviews ficam mais longos. → **Precisamos decidir** como explicar o cold-start: na média da validação os jogos novos caem com reviews, mas em consultas individuais podem subir. Subir ou cair numa busca livre não indica melhora, pois não há gabarito (seções 6 e 7).

## 2026-12-01 — Até onde os outros métodos melhoram? (Italo, só validação, 14.595 consultas)

Scripts exploratórios na CPU, fora do repositório; nenhum resultado oficial foi alterado e o teste não foi lido. As referências oficiais foram reproduzidas (BM25 0,381 / 0,132; BM25 com 10 reviews 0,449 / 0,166). Escolhas pela metade A (Recall@100); números abaixo na validação inteira (Recall@100 / NDCG@10).

- Vi que o BM25 com **todas** as 849.526 reviews elegíveis do treino (`k1` = 8, `b` = 0,8, na borda da grade de `b`) chega a **0,489 / 0,196**, e com um peso de popularidade dos últimos 90 dias do treino, `score × (1 + 0,4·ln(1 + n))`, a **0,519 / 0,240** (0,4 também é borda da grade). A F2 tem 0,629 / 0,290. Contra o BM25 com todas as reviews (sem popularidade), a F2 ganha +0,141 de Recall@100, IC pareado [0,134; 0,147].
  → **Precisamos decidir** se esse BM25 reforçado entra como baseline: a F2 aprendeu com 302 mil reviews, e o BM25 oficial com reviews vê só 180 mil, cortadas. *(seções 3, 5, 7)*
- Vi que, nos jogos **conhecidos**, o BM25 com todas as reviews e popularidade chega perto da F2 (0,633 × 0,632), mas só ele usava popularidade. Com popularidade nos dois (I03), 0,629 × **0,715**; nos **novos**, o BM25 perde por muito.
  → *(corrigido no mesmo dia)* Não há empate: o ganho neural existe nos conhecidos e é maior nos novos, 52% das consultas de teste. *(seções 5, 6, 8)*
- Vi que o BM25 pode ser "ajustado" aprendendo um peso por palavra nos mesmos pares da F (só metadados): **0,381 → 0,405**. Os pesos que mais caem são palavras de opinião ("really", "great", "good"); os que mais sobem, palavras de conteúdo e plataforma ("world", "battle", "multiplayer", "playstation").
  → Parte do ajuste é aprender quais palavras da review importam, mas isso recupera só uma fração do ganho. *(seção 6)*
- Vi que a popularidade dos últimos 30 dias do treino tem Recall@100 de **0,170**, contra 0,060 da popularidade total.
  → **Precisamos decidir** se a janela recente vira o baseline de popularidade. O efeito deve cair no teste, que começa 11 meses após o fim do treino. *(seções 3, 7)*
- Vi que RRF de F2 + BM25 com todas as reviews dá 0,635 / 0,298, e F2 + F2 sobre o catálogo com reviews + BM25, 0,641 / 0,303 (F2 sozinha 0,629 / 0,290; IC pareado não calculado). O teto da união F2 + BM25 no top 100 é 0,666.
  → Ganho pequeno; a fusão segue fora do escopo até a dupla decidir. *(seções 3, 6)*
- Vi que o BGE-M3 **base** quase não ganha com reviews no texto (0,300 → 0,299; jogos novos 0,294 → 0,177).
  → Sem ajuste, acrescentar reviews não resolve. *(seções 5, 6)*

## 2026-12-01 — I03: 56 rodadas de comparação (Italo, só validação)

Detalhes em `notas/I03.md` e `notas/I03-rodadas.md`; código em `src/avaliacao/variacoes.py`. Substitui os números exploratórios da entrada anterior onde divergirem (grade maior).

- Vi que o melhor léxico (BM25 com todas as reviews, peso por palavra aprendido e popularidade recente) chega a 0,532 / 0,240 e a F2, só com metadados, tem 0,629 / 0,289.
  → A busca neural **ajustada** vence mesmo os léxicos reforçados; a **base** perde. *(seções 5, 8)*
- Vi que a popularidade recente leva a F2 a 0,667 / 0,327, mas tira 0,039 de Recall@100 dos jogos novos e encolhe a cobertura.
  → **Precisamos decidir** (dupla) quais rodadas vão ao teste. Sugestão: P0, P1, T0, B1, B6, B11, B16, N0, F2, N6 e N8, fixadas antes de ler o teste. *(seções 5, 7)*

## 2026-12-01 — Similaridade semântica e o "jogo vazio" (Italo, só validação)

- Vi que, nas consultas que **não** dividem nenhuma palavra de conteúdo com os metadados do jogo certo (1.625), o Recall@100 é 0,000 no BM25, 0,017 no BGE-M3 base e 0,219 na F2; dividindo só palavras comuns (6.583), 0,081 / 0,101 / 0,447; com 3 ou mais raras (1.245), 0,976 / 0,871 / 0,990 (`artefatos/variacoes/sem_termos/fatias.csv`).
  → O ganho da F2 se concentra onde falta o termo exato. O base não entrega isso: aproxima textos de sentido parecido, e review e descrição são textos de tipos diferentes. *(seções 5, 6)*
- Vi que o jogo `B00GQFXGDG`, **sem título, features nem descrição**, aparece em 1º lugar em **30,9%** das consultas na F2 (29,6% na F; 28,0% na T6; 1,3% na A; 0,1% no base). Com reviews no texto, quem faz esse papel é um item chamado "Game" (24,8% na N5; 10,9% na N8). É o problema de *hubness*: um vetor genérico fica perto de todas as reviews vagas.
  → Tirar os 3 itens sem título da lista não muda o Recall@100 (nenhum é resposta na validação) e leva o NDCG@10 da F2 de 0,289 para 0,294 (calculado sobre o top 100 gravado, sem repor a 101ª posição). **Precisamos decidir** uma regra igual para todos os métodos (ex.: não indexar item sem texto) e se corrigimos o "Game"; na demo o efeito é visível. *(seções 3, 6, 7)*

## 2026-12-01 — Busca sem os termos exatos (Italo, 3.000 consultas da validação, `notas/I03b.md`)

- Vi que, apagando da review toda palavra que ela divide com os metadados do jogo certo, a F2 vai de 0,623 a 0,335, o BM25 com todas as reviews de 0,484 a 0,164 e o BGE-M3 base de 0,294 a 0,054; apagar a mesma quantidade de outras palavras quase não muda nada.
  → A vantagem da F2 sobre o BM25 cresce sem o termo exato (+0,139 → +0,171), mas a F2 também depende dele. *(seções 6, 7)*

## 2026-12-02 — Grade de híbridos, reranker, ANN e teste (Italo)

- Vi que juntar cada BM25 (oficial, com reviews, ajustado, ajustado + reviews) com cada modelo neural ajuda muito o BGE-M3 sem ajuste (0,300 → até 0,458) e quase nada o ajustado (0,629 → no máximo 0,633).
  → O ajuste fino já absorveu o que o casamento de palavras trazia; o híbrido não é o método recomendado. *(seções 5, 6)*
- Vi que o reranker bge-reranker-v2-m3 sem treino derruba o NDCG@10 da F2 (0,304 → 0,163) e, com reviews no texto do jogo, zera os jogos novos (0,269 → 0,069); ajustado com os nossos pares, chega a 0,272 e piora antes de alcançar a F2.
  → Treino interrompido pela regra D6; o reranker não entra no teste (D7). Combinado com a ordem da F2 (30%), dá +0,015 [+0,008; +0,021] na validação: vira a proposta de teste A/B. *(seções 3, 6, 7)*
- Vi que a busca exata da F2 leva 16 ms por consulta numa thread e o HNSW 0,7 ms, com Recall@100 real 0,619 contra 0,623; o PQ ocupa 35× menos memória e perde 0,073.
  → Pergunta 2: neste tamanho a exata já basta; o HNSW é a escolha quando o catálogo crescer. *(seção 4)*
- Vi que, no teste (12.085 consultas, rodado uma vez), a F2 tem 0,620 / 0,287 contra 0,396 / 0,140 do BM25, e o BGE-M3 sem ajuste 0,329 / 0,134; nos jogos novos, a F2 chega a 0,633.
  → Pergunta 1: a busca neural vence só depois do ajuste ao domínio. A validação previu bem o teste (0,629 → 0,620). *(seções 5, 7, 8)*

- Vi que as reviews ajudam o BM25 (Recall@100 no teste 0,396 → 0,440) e o TF-IDF (validação, 0,36 → 0,43), mas não o neural ajustado (0,620 → 0,615).
  → Decidimos (03/12) que na demo cada método abre no seu melhor texto: BM25 e TF-IDF com reviews, neural e híbrido sem; a opção na tela permite comparar. Um exemplo isolado em que o neural melhora com reviews não muda a média. *(seção 5 e Apêndice C)*
