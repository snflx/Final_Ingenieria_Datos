import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def process_sales_pipeline(input_csv, output_parquet):
    print("Initializing PySpark Session...")
    # Initialize SparkSession
    spark = SparkSession.builder \
        .appName("SalesDataProcessor") \
        .config("spark.sql.parquet.compression.codec", "snappy") \
        .getOrCreate()
        
    print(f"Loading sales CSV from: {input_csv}")
    # 1. Load the CSV file
    # We infer the schema and indicate that there is a header
    df = spark.read.csv(input_csv, header=True, inferSchema=True)
    
    print("\n--- Raw Data Schema ---")
    df.printSchema()
    
    print("Calculating 'total_venta' column (cantidad * precio)...")
    # 2. Calculate a new column total_venta (cantidad * precio)
    df_processed = df.withColumn("total_venta", col("cantidad") * col("precio"))
    
    print("\n--- Processed Data Sample (Top 20 rows) ---")
    # 3. Show the final result
    df_processed.show(20, truncate=False)
    
    print(f"Saving processed data in Parquet format to: {output_parquet}")
    # 4. Save processed data in Parquet format
    # Using mode("overwrite") to overwrite if files already exist
    df_processed.write.mode("overwrite").parquet(output_parquet)
    
    print("PySpark pipeline completed successfully!")
    spark.stop()

if __name__ == "__main__":
    input_path = "data/datos_ventas.csv"
    output_path = "data/procesado"
    
    # Run the pipeline
    process_sales_pipeline(input_path, output_path)
