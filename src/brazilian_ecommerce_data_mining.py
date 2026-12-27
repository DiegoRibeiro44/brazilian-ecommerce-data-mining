from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeRegressor, plot_tree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RANDOM_STATE = 42
# Número mínimo de pedidos em que um conjunto de produtos precisa aparecer junto.
MIN_ITEMSET_ORDERS = 3
RULE_COLUMNS = ["product_1", "product_2", "order_count", "support", "confidence", "lift"]
PHYSICAL_FEATURES = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
TREE_FEATURES = ["price", *PHYSICAL_FEATURES]
TREE_TARGET = "freight_value"


def load_csvs(data_dir: Path) -> dict[str, pd.DataFrame]:
    files = {
        "customers": "olist_customers_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "orders": "olist_orders_dataset.csv",
        "products": "olist_products_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "translation": "product_category_name_translation.csv",
    }
    return {name: pd.read_csv(data_dir / filename) for name, filename in files.items()}


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido; um pedido pode ter vários pagamentos (ex.: cartão + voucher)."""
    return payments.groupby("order_id", as_index=False).agg(
        order_payment_value=("payment_value", "sum"),
        payment_count=("payment_value", "size"),
        max_payment_installments=("payment_installments", "max"),
        payment_types=("payment_type", lambda x: ", ".join(sorted(x.dropna().unique()))),
    )


def aggregate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por pedido: nota média e o comentário não vazio mais recente."""
    ordered = reviews.sort_values("review_creation_date", kind="stable")
    return ordered.groupby("order_id", as_index=False).agg(
        review_score_mean=("review_score", "mean"),
        review_count=("review_id", "size"),
        # "last" ignora valores ausentes.
        review_comment_message=("review_comment_message", "last"),
    )


def build_consolidated_dataset(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Integra as tabelas mantendo exatamente uma linha por item de pedido."""
    items = frames["items"]
    # validate="many_to_one" faz o merge falhar se a tabela da direita repetir a chave.
    products = pd.merge(
        frames["products"], frames["translation"], on="product_category_name", how="left", validate="many_to_one"
    )
    merged = items
    for table, key in [
        (frames["orders"], "order_id"),
        (products, "product_id"),
        (aggregate_payments(frames["payments"]), "order_id"),
        (frames["customers"], "customer_id"),
        (frames["sellers"], "seller_id"),
        (aggregate_reviews(frames["reviews"]), "order_id"),
    ]:
        merged = pd.merge(merged, table, on=key, how="left", validate="many_to_one")

    if len(merged) != len(items) or merged.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("A base consolidada deveria ter exatamente uma linha por item de pedido.")
    return merged


def run_association_rules(order_items: pd.DataFrame, sample_frac: float) -> pd.DataFrame:
    """Regras entre produtos comprados no mesmo pedido, amostrando pedidos inteiros.

    Só pedidos com 2+ produtos distintos podem formar pares, então a matriz do Apriori
    usa apenas eles e os produtos que ocorrem neles o suficiente. As contagens são depois
    referidas a todos os pedidos amostrados, inclusive os de um só produto: suporte,
    confiança e lift são os mesmos que se obteriam com a matriz completa.
    """
    baskets = order_items[["order_id", "product_id"]].drop_duplicates()
    order_ids = pd.Series(sorted(baskets["order_id"].unique()))
    sampled_ids = order_ids.sample(frac=sample_frac, random_state=RANDOM_STATE)
    baskets = baskets[baskets["order_id"].isin(sampled_ids)]
    orders_per_product = baskets["product_id"].value_counts()

    multi = baskets[baskets.groupby("order_id")["product_id"].transform("size") >= 2]
    product_counts = multi["product_id"].value_counts()
    multi = multi[multi["product_id"].isin(product_counts[product_counts >= MIN_ITEMSET_ORDERS].index)]
    print(
        f"Association rules: {len(sampled_ids)} sampled orders, {multi['order_id'].nunique()} usable baskets, "
        f"{multi['product_id'].nunique()} products"
    )
    if multi.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    transactions = pd.crosstab(multi["order_id"], multi["product_id"]).astype(bool)
    # O desconto de 0,5 evita perder conjuntos no limite por arredondamento.
    min_support = (MIN_ITEMSET_ORDERS - 0.5) / len(transactions)
    itemsets = apriori(transactions, min_support=min_support, use_colnames=True, low_memory=True)

    counts = (itemsets["support"] * len(transactions)).round()
    single = itemsets["itemsets"].map(len) == 1
    counts[single] = itemsets.loc[single, "itemsets"].map(lambda x: orders_per_product[next(iter(x))])
    itemsets["support"] = counts / len(sampled_ids)
    if single.all():
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = association_rules(itemsets, metric="lift", min_threshold=1)
    rules["order_count"] = (rules["support"] * len(sampled_ids)).round().astype(int)
    rules["product_1"] = rules["antecedents"].apply(lambda x: ", ".join(map(str, sorted(x))))
    rules["product_2"] = rules["consequents"].apply(lambda x: ", ".join(map(str, sorted(x))))
    return rules[RULE_COLUMNS].sort_values(["lift", "order_count"], ascending=False)


def run_sentiment_classifier(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Naive Bayes com rótulo derivado da nota: 4-5 positivo, 1-2 negativo, 3 fora do treino e do teste."""
    # O mesmo review_id pode estar ligado a mais de um pedido; conta uma vez só.
    comments = (
        reviews.dropna(subset=["review_comment_message", "review_score"])
        .drop_duplicates("review_id")[["review_id", "review_score", "review_comment_message"]]
        .reset_index(drop=True)
    )
    vectorizer = CountVectorizer(strip_accents="unicode")
    # Textos com os mesmos termos formam um grupo e ficam inteiros no treino ou no teste.
    analyzer = vectorizer.build_analyzer()
    comments["group"] = comments["review_comment_message"].map(lambda text: " ".join(sorted(analyzer(text))))
    comments = comments[comments["group"] != ""].reset_index(drop=True)
    comments["label"] = comments["review_score"].map({1: "negativo", 2: "negativo", 4: "positivo", 5: "positivo"})

    labeled = comments.dropna(subset=["label"])
    if labeled.groupby("label")["group"].nunique().reindex(["negativo", "positivo"], fill_value=0).min() < 5:
        raise ValueError("São necessários ao menos 5 comentários distintos de cada classe para treinar o sentimento.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_pos, test_pos = next(splitter.split(labeled, labeled["label"], labeled["group"]))
    train, test = labeled.iloc[train_pos], labeled.iloc[test_pos]

    x_train = vectorizer.fit_transform(train["review_comment_message"])
    x_test = vectorizer.transform(test["review_comment_message"])
    model = MultinomialNB().fit(x_train, train["label"])
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, train["label"])

    rows = []
    for name, estimator in [("naive_bayes", model), ("baseline_majority", baseline)]:
        predicted = estimator.predict(x_test)
        rows.append(
            {
                "model": name,
                "balanced_accuracy": balanced_accuracy_score(test["label"], predicted),
                "macro_f1": f1_score(test["label"], predicted, average="macro", zero_division=0),
                "accuracy": accuracy_score(test["label"], predicted),
                "n_train": len(train),
                "n_test": len(test),
                "test_positive_share": (test["label"] == "positivo").mean(),
            }
        )

    comments["predicted"] = model.predict(vectorizer.transform(comments["review_comment_message"]))
    comments["split"] = "fora"
    comments.loc[train.index, "split"] = "treino"
    comments.loc[test.index, "split"] = "teste"
    return comments.drop(columns="group"), pd.DataFrame(rows)


def run_decision_tree(consolidated: pd.DataFrame) -> tuple[DecisionTreeRegressor, pd.DataFrame]:
    """Prevê o frete de cada item a partir do preço, do peso e das dimensões do produto."""
    data = consolidated.dropna(subset=[TREE_TARGET])
    x = data[TREE_FEATURES].astype(float)
    # Peso ou dimensão zero é fisicamente impossível: trata como ausente.
    x[PHYSICAL_FEATURES] = x[PHYSICAL_FEATURES].mask(x[PHYSICAL_FEATURES] <= 0)
    y = data[TREE_TARGET]

    # Separa por produto: o mesmo produto não aparece no treino e no teste.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train, test = next(splitter.split(x, y, groups=data["product_id"]))
    imputer = SimpleImputer(strategy="median").fit(x.iloc[train])
    x_train, x_test = imputer.transform(x.iloc[train]), imputer.transform(x.iloc[test])
    y_train, y_test = y.iloc[train], y.iloc[test]

    model = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE).fit(x_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(x_train, y_train)
    metrics = pd.DataFrame(
        [
            {
                "model": name,
                "r2": r2_score(y_test, estimator.predict(x_test)),
                "mae": mean_absolute_error(y_test, estimator.predict(x_test)),
                "n_train": len(train),
                "n_test": len(test),
            }
            for name, estimator in [("decision_tree", model), ("baseline_mean", baseline)]
        ]
    )
    return model, metrics


def save_tree_figure(model: DecisionTreeRegressor) -> None:
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=TREE_FEATURES, filled=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "decision_tree.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Olist data mining workflows.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--sample-frac", type=float, default=0.05, help="Fraction of whole orders used in the association rules."
    )
    return parser.parse_args()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    args = parse_args()
    frames = load_csvs(Path(args.data_dir))
    consolidated = build_consolidated_dataset(frames)
    consolidated.to_csv(OUTPUTS_DIR / "consolidated_dataset.csv", index=False)

    consolidated.describe(include="all").transpose().to_csv(OUTPUTS_DIR / "dataset_profile.csv")
    run_association_rules(frames["items"], args.sample_frac).to_csv(OUTPUTS_DIR / "association_rules.csv", index=False)
    predictions, sentiment_metrics = run_sentiment_classifier(frames["reviews"])
    predictions.to_csv(OUTPUTS_DIR / "sentiment_predictions.csv", index=False)
    sentiment_metrics.to_csv(OUTPUTS_DIR / "sentiment_metrics.csv", index=False)

    tree_model, tree_metrics = run_decision_tree(consolidated)
    save_tree_figure(tree_model)
    tree_metrics.to_csv(OUTPUTS_DIR / "decision_tree_metrics.csv", index=False)

    print(sentiment_metrics.to_string(index=False))
    print(tree_metrics.to_string(index=False))
    print(f"Outputs saved to: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
