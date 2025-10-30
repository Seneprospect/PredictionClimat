import streamlit as st
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, DoubleType, StringType
from pyspark.sql.functions import col, mean, to_date
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------
# Initialisation Spark
# ---------------------
spark = SparkSession.builder \
    .appName("ClimateCrisisPrediction") \
    .getOrCreate()

st.title("🌍 Prédiction climatique (Sénégal 2000-2023) avec Spark & Streamlit")

# Style personnalisé
st.markdown(
    """
    <style>
    /* Fond de page */
.stApp {
   background-image: url("Ce Pc/Documents/IMG3.jpg");
\PythonProject\globcris.jpg");
    background-size: cover;      /* l'image couvre tout l'écran */
    background-repeat: no-repeat; /* pas de répétition */
    background-attachment: fixed; /* reste fixe au scroll */
    background-position: center;  /* centré */
    color: black;               /* couleur du texte pour contraste */
}

    /* Titres */
    h1, h2, h3 {
        color: #1f77b4;
    }

    /* Boutons */
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 10px;
        padding: 0.6em 1em;
    }

    .stButton>button:hover {
        background-color: #105080;
        color: #fff;
    }

    /* Widgets */
    .stSelectbox, .stFileUploader {
        background-color: white;
        border-radius: 8px;
        padding: 0.5em;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------
# Upload du fichier
# ---------------------
uploaded_file = st.file_uploader("Chargez le fichier CSV `Senegal_ClimateData_2000_2023.csv`", type=["csv"])

if uploaded_file is not None:
    # Sauvegarde locale
    with open("uploaded_data.csv", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Schéma correspondant au CSV fourni
    schema = StructType() \
        .add("system:index", StringType()) \
        .add("LST_Day_1km", DoubleType()) \
        .add("NDVI", DoubleType()) \
        .add("date", StringType()) \
        .add("precipitation", DoubleType()) \
        .add("soil_moisture", DoubleType()) \
        .add(".geo", StringType())

    # Lecture du CSV
    df = spark.read.csv("uploaded_data.csv", schema=schema, header=True)

    #  Conversion en vrai type date
    df = df.withColumn("date", to_date(col("date"), "yyyy-MM-dd"))

    # Supprimer les colonnes inutiles
    df = df.drop("system:index", ".geo")

    st.subheader("📊 Aperçu des données")
    st.write(df.limit(10).toPandas())

    # ---------------------
    # Vérification des valeurs manquantes
    # ---------------------
    st.subheader("🔍 Valeurs manquantes (%)")
    st.write(df.toPandas().isna().mean() * 100)

    # ---------------------
    # Choix de la variable cible
    # ---------------------
    target_variable = st.selectbox(
        "🎯 Choisissez la variable cible à prédire",
        ["soil_moisture", "precipitation", "LST_Day_1km", "NDVI"]
    )

    # ---------------------
    # Remplissage des NaN
    # ---------------------
    mean_values = df.select(
        mean(col("NDVI")).alias("NDVI"),
        mean(col("LST_Day_1km")).alias("LST_Day_1km"),
        mean(col("precipitation")).alias("precipitation"),
        mean(col("soil_moisture")).alias("soil_moisture")
    ).collect()[0].asDict()

    fill_dict = {k: (v if v is not None else 0.0) for k, v in mean_values.items()}
    df = df.na.fill(fill_dict)

    # ---------------------
    # Préparation des features
    # ---------------------
    feature_cols = [c for c in ["NDVI", "LST_Day_1km", "precipitation", "soil_moisture"] if c != target_variable]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    df_model = assembler.transform(df).select("features", target_variable, "date")

    # ---------------------
    # Split train/test
    # ---------------------
    (trainingData, testData) = df_model.randomSplit([0.7, 0.3], seed=42)

    if trainingData.count() > 0 and testData.count() > 0:
        # ---------------------
        # Modèle RandomForest
        # ---------------------
        rf = RandomForestRegressor(labelCol=target_variable, featuresCol="features", numTrees=50)
        model = rf.fit(trainingData)

        # Prédictions
        predictions = model.transform(testData)

        # Évaluation
        evaluator = RegressionEvaluator(labelCol=target_variable, predictionCol="prediction", metricName="rmse")
        rmse = evaluator.evaluate(predictions)

        st.subheader("📈 Résultats du modèle")
        st.write(f"Variable cible : **{target_variable}**")
        st.write(f"Erreur quadratique moyenne (RMSE) : {rmse:.4f}")

        # ---------------------
        # Scatter Plot
        # ---------------------
        st.subheader("📉 Prédictions vs Valeurs réelles")
        pdf = predictions.toPandas()
        plt.figure(figsize=(8,6))
        plt.scatter(pdf[target_variable], pdf["prediction"], alpha=0.6, c="royalblue")
        plt.xlabel(f"Valeurs réelles ({target_variable})")
        plt.ylabel("Valeurs prédites")
        plt.title(f"Comparaison Réel vs Prédit ({target_variable})")
        st.pyplot(plt)

        # ---------------------
        # Visualisation temporelle
        # ---------------------
        if "date" in pdf.columns and not pdf["date"].isna().all():
            st.subheader("📆 Évolution temporelle")
            pdf_sorted = pdf.sort_values("date")
            plt.figure(figsize=(10,6))
            plt.plot(pdf_sorted["date"], pdf_sorted[target_variable], label="Réel", color="green", marker="o")
            plt.plot(pdf_sorted["date"], pdf_sorted["prediction"], label="Prédit", color="orange", marker="x")
            plt.xticks(rotation=45)
            plt.xlabel("Date")
            plt.ylabel(target_variable)
            plt.title(f"Évolution réelle vs prédite ({target_variable})")
            plt.legend()
            st.pyplot(plt)
        else:
            st.info("⚠️ Pas de dates valides pour tracer une évolution temporelle.")
    else:
        st.error("⚠️ Pas assez de données après le split train/test. Vérifiez votre CSV.")
