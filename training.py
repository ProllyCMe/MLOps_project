import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

# --- Чтение данных из S3-хранилища. Параметры и ключи - отдельно в других ноутбуках ---
def read_s3_csv(bucket, key, s3):
    
    response = s3.get_object(Bucket=bucket, Key=key)
    result = pd.read_csv(response['Body'], dtype={"id": "string"})

    return result

# --- Предобработка датасета: убираем дубликаты и сбрасываем пропуски ---
def prepare_data(dataset):
    
    # убрала дубли, оставив первое вхождение
    df = dataset.copy().drop_duplicates(
        subset=dataset.columns.drop('listing_id'),
        keep='first'
    ).reset_index(drop=True)
    
    # убрала пропуски в будущем таргете
    # остальные пропуски в пайплайне заполню медианами
    # для повышения устойчивости к выбросам 
    # (для числовых и категориальных признаков)
    df = df.dropna(subset=['price'])

    return df

# --- Делим на обучающую и тестовую выборки ---
# в предобработке утечки нет, так как мы скидываем дубликаты по первому вхождению
# и убираем пропуски, где нет целевой переменной
def split_data (df):
    df = prepare_data(df)
    X = df.drop(columns=['price', 'listing_id'],
                errors='ignore')
    y = df['price']

    X['snapshot_date'] = X['snapshot_date'].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42)

    return X_train, X_test, y_train, y_test

# --- Строим пайплайн ---
# тут добавляем флажок для интерцепта (свободного члена регрессии), чтобы выключить его на экспериментах mlflow
def make_pipeline (X, fit_intercept=True):
    
    # собрали в список колонки с категориальными признаками
    category_columns = [
        'neighbourhood_cleansed',
        'property_type',
        'room_type',
        'snapshot_date'
    ]

    # остальные собрали в список числовых
    numeric_columns = [
        name for name in X.columns
        if name not in category_columns
    ]

    # обработали числовые признаки - пропуски заполнили медианой
    numeric_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])
    # обработали категориальные признаки - пропуски заполнили медианой, применили OHE
    categorical_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='constant',
                               fill_value='missing')),
        ('encode',
         OneHotEncoder(handle_unknown='ignore', 
                       sparse_output=False))
    ])

    # собрали предобработку
    preprocessor = ColumnTransformer([
        ('numbers', numeric_pipeline, numeric_columns),
        ('category', categorical_pipeline,
         category_columns)
    ])

    # собрали пайплайн - предобработка и линейная регрессия для модели
    pipeline = Pipeline([
        ('prepare', preprocessor),
        ('model',
         LinearRegression(fit_intercept=fit_intercept))
    ])

    return pipeline

# --- Вернули наш отчет по метрикам в виде датафрейма ---
def evaluate (y_test, predictions):
    
    report = {
        'MAE': mean_absolute_error(y_test, predictions),
        'RMSE': root_mean_squared_error(y_test, predictions),
        'R2': r2_score(y_test, predictions)
    }
    
    return report