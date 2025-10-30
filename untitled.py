from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, DoubleType, StringType
from pyspark.sql.functions import regexp_extract

import os

# Initialiser Spark
spark = SparkSession.builder.appName("SatelliteDataTest").getOrCreate()

# Définir le schéma attendu
schema = StructType() \
    .add("NDVI", DoubleType()) \
    .add("LST_Day_1km", DoubleType()) \
    .add("precipitation", DoubleType()) \
    .add("soil_moisture_am", DoubleType()) \
    .add("date", StringType()) \
    .add(".geo", StringType())

#spark-submit mon_script_spark.pyDéfinir le chemin absolu vers le fichier CSV
csv_path = os.path.join("C:/Users/pc/PycharmProjects/PythonProject", "SatelliteData_NDVI_LST_PCP_SM_2021.csv")

# Charger le fichier avec Spark
df = spark.read.csv(csv_path, header=True, schema=schema)

# Afficher un aperçu pour confirmer le chargement
print(" Schéma du DataFrame :")
df.printSchema()
print(" Premières lignes :")
df.show(5)

#S’assurer que le DataFrame contient bien des données
row_count = df.count()
print("Nombre de lignes chargées :", row_count)

# Nettoyage : suppression des valeurs nulles
df_clean = df.na.drop()

# Extraction des coordonnées
df_clean = df_clean.withColumn("longitude", regexp_extract(".geo", r"\((.*),", 1).cast(DoubleType()))
df_clean = df_clean.withColumn("latitude", regexp_extract(".geo", r",(.*)\)", 1).cast(DoubleType()))

print(" Données nettoyées et géolocalisées :")
df_clean.select("longitude", "latitude", "NDVI", "LST_Day_1km").show(5)
