#Создайте локальный интерфейс анализа результатов инференса. Production-мониторинг и Docker не нужны.
# • работающее Streamlit-приложение.
# • загрузка CSV с предсказаниями.
# • число объектов, распределение предсказаний и релевантные статистики.
# • минимум две визуализации.
# • сравнение базовой и новой выборок по распределению предсказаний. Если истинных меток нет, метрики качества считать необязательно. Можно использовать заранее подготовленные CSV без обращения к API.
import streamlit as st
import pandas as pd
import numpy as np


st.title('Анализ цен на размещение в местах коллективного размещения на примере Airbnb')
st.write('Небольшое демо предсказаний цены размещения')

# добавляем просмотр CSV
st.title("Просмотр CSV")
uploaded = st.file_uploader("Выберите CSV", type=["csv"])

# добавляем обработку ошибок, если датасет не подгружается, используется мой стоковый
try:
    df = pd.read_csv(uploaded) if uploaded is not None else pd.read_csv('data/streamlit_dataset.csv')
except (ValueError, UnicodeError, FileNotFoundError, pd.errors.ParserError) as error:
     st.error(f"Не удалось прочитать CSV: {error}")
     st.stop()

# выводим некоторую информацию о датафрейме
st.metric("Строк", len(df))
st.dataframe(df.head(50))
st.write("Пропуски по столбцам")
st.bar_chart(df.isna().sum())


# мастерим карточки со статистиками
# разделим обратно на трейн и тест мою инфу
df_train = df[df['type'] == 'train']
df_test = df[df['type'] == 'test']

# и считаем статистики для карточки
from training import evaluate

train_metrics = evaluate(df_train['price'], df_train['price_predict'])
test_metrics = evaluate(df_test['price'], df_test['price_predict'])

st.title("Характеристики датасета")
st.caption("Число объектов на выборках / метрики ошибок")

# создали контейнеры и заполнили их статистикой
c1, c2, c3, c4 = st.columns(4)
c1.metric("Число объектов на train", f"{df_train.shape[0]}")
c2.metric("MAE на train", f"{train_metrics['MAE']:.3f}")
c3.metric("Число объектов на test", f"{df_test.shape[0]}")
c4.metric("MAE на test", f"{test_metrics['MAE']:.3f}")

# рисуем скаттерплот
st.title("Фактическая vs прогнозная цена")
st.scatter_chart(df, x='price', y='price_predict', color="type")

# Сравниваем распределения предсказаний на train и test
st.title("Изменение входных данных и предсказания")
st.caption("Train vs test")


reference = df_train['price_predict']
current = df_test['price_predict']

c1, c2 = st.columns(2)
c1.metric("Цена на train: среднее", f"{reference.mean():.2f}")
c2.metric("Цена на test: среднее", f"{current.mean():.2f}")

# гистограмма распределения цен на трейне и тесте
bins = np.linspace(
    df['price_predict'].min(),
    df['price_predict'].max(),
    21
)

hist = pd.DataFrame({
    "Train": pd.cut(reference, bins, include_lowest = True).value_counts(normalize=True, sort=False),
    "Test": pd.cut(current, bins, include_lowest = True).value_counts(normalize=True, sort=False),
})
hist.index = [
    f"{i:02d}. {interval}"
    for i, interval in enumerate(hist.index, start=1)
]
st.bar_chart(hist, stack=False)