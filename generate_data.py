import csv
import os
import random
from datetime import datetime, timedelta

def generate_sales_data(output_path, num_records=1000):
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Products catalog with fixed prices and categories
    catalog = {
        "Laptop": {"precio": 2500, "categoria": "Equipos"},
        "Mouse": {"precio": 50, "categoria": "Periféricos"},
        "Teclado": {"precio": 120, "categoria": "Periféricos"},
        "Monitor": {"precio": 350, "categoria": "Equipos"},
        "Auriculares": {"precio": 80, "categoria": "Accesorios"},
        "Webcam": {"precio": 90, "categoria": "Accesorios"},
        "Disco SSD": {"precio": 150, "categoria": "Accesorios"},
        "Tarjeta Gráfica": {"precio": 800, "categoria": "Equipos"}
    }
    
    regiones = ["Norte", "Sur", "Este", "Oeste"]
    
    # Start date: 6 months ago from 2026-06-01
    start_date = datetime(2025, 12, 1)
    
    # 1. Start with the mandatory 3 rows
    data = [
        {"id_venta": 1, "fecha": "2026-06-01", "producto": "Laptop", "cantidad": 2, "precio": 2500, "categoria": "Equipos", "region": "Norte"},
        {"id_venta": 2, "fecha": "2026-06-01", "producto": "Mouse", "cantidad": 5, "precio": 50, "categoria": "Periféricos", "region": "Sur"},
        {"id_venta": 3, "fecha": "2026-06-01", "producto": "Teclado", "cantidad": 3, "precio": 120, "categoria": "Periféricos", "region": "Este"}
    ]
    
    # 2. Generate dummy data for the rest
    random.seed(42)  # For reproducibility
    
    for i in range(4, num_records + 1):
        # Pick a random product
        prod = random.choice(list(catalog.keys()))
        prod_info = catalog[prod]
        
        # Quantity
        # Laptops and Graphics cards are expensive, so lower quantities
        if prod in ["Laptop", "Tarjeta Gráfica"]:
            cant = random.randint(1, 3)
        else:
            cant = random.randint(1, 10)
            
        precio = prod_info["precio"]
        cat = prod_info["categoria"]
        region = random.choice(regiones)
        
        # Random date in the 6 month window
        random_days = random.randint(0, 180)
        date_val = start_date + timedelta(days=random_days)
        fecha_str = date_val.strftime("%Y-%m-%d")
        
        data.append({
            "id_venta": i,
            "fecha": fecha_str,
            "producto": prod,
            "cantidad": cant,
            "precio": precio,
            "categoria": cat,
            "region": region
        })
        
    # Sort data by date and ID, but keeping the first three rows or sorting everything?
    # Sorting everything except first three by ID makes sense, or just sort by date. 
    # Let's keep it sorted by id_venta which is already 1, 2, 3...
    
    # Write to CSV
    fields = ["id_venta", "fecha", "producto", "cantidad", "precio", "categoria", "region"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in data:
            writer.writerow(row)
            
    print(f"Generated {len(data)} sales records at '{output_path}' successfully.")

if __name__ == "__main__":
    generate_sales_data("data/datos_ventas.csv", 1000)
