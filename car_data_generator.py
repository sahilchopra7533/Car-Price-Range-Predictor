# car_data_generator.py
import numpy as np
import pandas as pd

def generate_car_data(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    
    # Features
    engine_size = np.random.normal(2.0, 0.8, n_samples)  # liters
    horsepower = np.random.normal(150, 60, n_samples)  # hp
    mileage = np.random.normal(15, 5, n_samples)  # km/L
    year = np.random.randint(2000, 2024, n_samples)  # manufacturing year
    owners = np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.4, 0.2, 0.1])
    fuel_type = np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2])  # 0=Petrol, 1=Diesel, 2=Electric
    transmission = np.random.binomial(1, 0.4, n_samples)  # 0=Manual, 1=Automatic
    accident_history = np.random.binomial(1, 0.2, n_samples)  # 0=No, 1=Yes
    
    # Clamp values
    engine_size = np.clip(engine_size, 0.8, 6.0)
    horsepower = np.clip(horsepower, 50, 600)
    mileage = np.clip(mileage, 5, 30)
    
    # Calculate price score (0 = Budget, 1 = Mid, 2 = Luxury)
    price_score = (
        0.5 * engine_size +
        0.03 * horsepower -
        0.1 * mileage +  # lower mileage = higher price
        0.05 * (year - 2000) +
        -0.2 * owners +
        0.3 * (fuel_type == 2) +  # electric premium
        0.2 * transmission +
        -0.3 * accident_history
    )
    
    # Add noise
    noise = np.random.normal(0, 0.5, n_samples)
    final_score = price_score + noise
    
    # Multi-class target (0=Budget, 1=Mid, 2=Luxury)
    # Budget: score < 4, Mid: 4-7, Luxury: >7
    price_category = np.zeros(n_samples, dtype=int)
    price_category[final_score > 7] = 2  # Luxury
    price_category[(final_score > 4) & (final_score <= 7)] = 1  # Mid
    # Budget remains 0
    
    # Add 8% label noise
    noise_idx = np.random.choice(n_samples, size=int(0.08*n_samples), replace=False)
    for idx in noise_idx:
        current = price_category[idx]
        options = [0, 1, 2]
        options.remove(current)
        price_category[idx] = np.random.choice(options)
    
    df = pd.DataFrame({
        'engine_size': engine_size,
        'horsepower': horsepower,
        'mileage': mileage,
        'year': year,
        'owners': owners,
        'fuel_type': fuel_type,
        'transmission': transmission,
        'accident_history': accident_history,
        'price_category': price_category  # 0=Budget, 1=Mid, 2=Luxury
    })
    
    return df

if __name__ == "__main__":
    df = generate_car_data()
    df.to_csv("car_data.csv", index=False)
    print(f"Saved car_data.csv with {len(df)} samples")
    print(f"Price distribution:")
    print(df['price_category'].value_counts().sort_index())
    print("0=Budget, 1=Mid, 2=Luxury")