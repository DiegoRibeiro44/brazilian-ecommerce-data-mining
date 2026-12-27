# Brazilian Ecommerce Data Mining

Pipeline em Python que integra as tabelas do dataset público **Olist (Brazilian E-Commerce)** e aplica, em um único fluxo reproduzível, técnicas de mineração de dados: consolidação de tabelas, regras de associação, classificação de sentimento e árvore de decisão.

## Problema resolvido

Reúne diferentes técnicas de mineração e modelagem sobre dados reais de marketplace em um pipeline único, servindo como demonstração prática de análise de e-commerce de ponta a ponta.

## O que o pipeline entrega

- consolidação de 8 tabelas do Olist em uma base única, com uma linha por item de pedido;
- perfilamento estatístico da base integrada;
- regras de associação entre produtos comprados no mesmo pedido (algoritmo Apriori);
- classificação de sentimento em comentários (Naive Bayes), avaliada contra a classe majoritária;
- árvore de decisão que estima o frete do item, avaliada contra a média, com exportação visual.

## Stack

- Python 3.10+
- pandas
- scikit-learn
- mlxtend
- matplotlib

## Estrutura

```text
brazilian-ecommerce-data-mining/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── external/        # CSVs do Olist (não versionados)
├── outputs/
│   └── figures/         # gráficos gerados
└── src/
    └── brazilian_ecommerce_data_mining.py
```

## Dados

O projeto usa o **Brazilian E-Commerce Public Dataset by Olist**, disponível no Kaggle:
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>

Baixe os CSVs e coloque-os em `data/external/olist/`. São esperados os arquivos:

- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

Os dados não são versionados (ver `.gitignore`); cada máquina baixa a própria cópia.

## Como executar

```bash
# 1. crie e ative um ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. instale as dependências
pip install -r requirements.txt

# 3. rode o pipeline apontando para a pasta dos CSVs (a partir da raiz do projeto)
python src/brazilian_ecommerce_data_mining.py --data-dir data/external/olist
```

Parâmetro opcional `--sample-frac` controla a fração de **pedidos inteiros** usada nas regras de associação (padrão `0.05`; use `1` para todos):

```bash
python src/brazilian_ecommerce_data_mining.py --data-dir data/external/olist --sample-frac 1
```

## Métodos

**Consolidação.** Um pedido pode ter vários pagamentos e várias avaliações. Ambos são agregados para
uma linha por pedido antes da junção, e o script falha se a base final não tiver exatamente uma linha
por item. Pagamentos viram `order_payment_value` (soma), `payment_count`, `max_payment_installments` e
`payment_types`; avaliações viram `review_score_mean`, `review_count` e o comentário mais recente.
Essas colunas são do **pedido** e se repetem em cada item: não some `order_payment_value` sobre as linhas.

**Regras de associação.** A amostra é de pedidos inteiros, para não quebrar cestas. Só pedidos com dois ou
mais produtos distintos podem formar regras, então o Apriori roda apenas neles, o que mantém a matriz
pequena. Suporte, confiança e lift são calculados sobre **todos** os pedidos amostrados, inclusive os de
um só produto, e por isso não ficam inflados pelo filtro. Um conjunto precisa aparecer em ao menos 3
pedidos (`MIN_ITEMSET_ORDERS`), e só regras com lift ≥ 1 são mantidas.

**Sentimento.** O rótulo vem da nota da avaliação: 4 e 5 são positivos, 1 e 2 negativos, e 3 fica fora do
treino e do teste. Os comentários vêm direto da tabela de avaliações, sem repetição de `review_id`. A
divisão é de cerca de 80/20, estratificada por classe, e comentários com os mesmos termos ficam sempre do
mesmo lado. Comentários sem nenhum termo (só emojis, por exemplo) são descartados. As métricas principais
são acurácia balanceada e macro F1, porque as classes são desbalanceadas; a referência é prever sempre a
classe majoritária.

**Árvore de decisão.** Estima `freight_value` a partir do preço, do peso e das dimensões do produto. Peso ou
dimensão ausente ou zero é preenchido com a mediana do treino. A divisão é 70/30 por produto, de modo que
nenhum produto aparece nos dois lados. R² e MAE são comparados com prever sempre a média.

## Resultado esperado

Arquivos gerados em `outputs/`:

- `consolidated_dataset.csv` — base integrada
- `dataset_profile.csv` — perfil estatístico
- `association_rules.csv` — regras de associação, com o número de pedidos que sustenta cada uma (`order_count`)
- `sentiment_predictions.csv` — nota, rótulo e previsão por comentário; `split` indica `treino`, `teste` ou `fora` (nota 3)
- `sentiment_metrics.csv` — métricas de sentimento no teste, modelo e referência
- `decision_tree_metrics.csv` — R² e MAE no teste, modelo e referência
- `figures/decision_tree.png` — visualização da árvore

### Resultados com os dados do Olist

Execução com `--sample-frac 1` (112.650 itens). As métricas são do conjunto de teste:

| Análise | Modelo | Referência |
|---|---|---|
| Sentimento: acurácia balanceada | 0,907 | 0,500 |
| Sentimento: macro F1 | 0,900 | 0,415 |
| Frete: R² | 0,403 | -0,002 |
| Frete: MAE | R$ 7,10 | R$ 8,88 |

As regras de associação saíram de só 1.281 pedidos com dois ou mais produtos, entre 98.666. Foram 138 regras, e o
par mais frequente aparece em 34 pedidos: são indícios, não padrões fortes.

## Limites

- A maioria dos pedidos do Olist tem um só produto. Com a amostra padrão de 5%, é possível que poucas regras
  (ou nenhuma) sejam encontradas; prefira `--sample-frac 1`. Regras com `order_count` baixo são exploratórias,
  mesmo com lift alto.
- A nota é um rótulo aproximado: há comentários que não combinam com a nota dada. Em `sentiment_predictions.csv`,
  só as linhas `teste` servem para avaliar o modelo.
- O frete também depende da distância entre vendedor e cliente, que a árvore não usa. Ela é rasa
  (profundidade 3) para ser legível, não para prever bem.

## Licença

Código sob a [licença MIT](LICENSE). Dados, enunciados e outros materiais de terceiros seguem os termos de origem.
