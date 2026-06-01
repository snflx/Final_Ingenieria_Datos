import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def train_and_save_model(data_csv, model_output_path):
    print(f"Loading data for training from: {data_csv}")
    df = pd.read_csv(data_csv)
    
    # 1. Feature Engineering
    # Convert fecha to datetime and extract time features
    df['fecha'] = pd.to_datetime(df['fecha'])
    df['mes'] = df['fecha'].dt.month
    df['dia_semana'] = df['fecha'].dt.dayofweek
    
    # Define features and target
    # We want to predict 'cantidad' (demand) based on product, region, price, and time of year/week
    X = df[['producto', 'precio', 'region', 'mes', 'dia_semana']]
    y = df['cantidad']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Build Pipeline
    categorical_features = ['producto', 'region']
    numerical_features = ['precio', 'mes', 'dia_semana']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', 'passthrough', numerical_features)
        ])
        
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42))
    ])
    
    # 3. Train Model
    print("Training RandomForestRegressor model...")
    pipeline.fit(X_train, y_train)
    
    # 4. Evaluate Model
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print("\n--- Model Evaluation ---")
    print(f"R2 Score:  {r2:.4f}")
    print(f"MAE:       {mae:.4f} (unidades)")
    print(f"RMSE:      {rmse:.4f} (unidades)")
    
    # Ensure models directory exists
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    
    # 5. Save model
    print(f"Saving trained model pipeline to: {model_output_path}")
    with open(model_output_path, 'wb') as f:
        pickle.dump(pipeline, f)
        
    print("Model training and saving completed successfully!")

if __name__ == "__main__":
    train_and_save_model("data/datos_ventas.csv", "models/modelo_ventas.pkl")
