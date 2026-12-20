import pytest
import pandas as pd
import numpy as np
import pickle

from training import prepare_data, split_data, make_pipeline

# подготавливаем признаки
def test_select_features():
     data = pd.DataFrame({
         "price": [20, 50, 40, 60, None],
         "rooms": [2.0, 5.0, 3.0, 4.0, 0.0],
         "bathrooms": [1.0, 2.0, 1.0, 3.0, 1.0],
         "listing_id": ["a", "b", "c", 'd', 'e'],
     })
     result = prepare_data(data)
     
     assert list(result.columns) == ["price", "rooms",
                                    "bathrooms",
                                    'listing_id']
     assert result.shape == (4, 4)
     assert result["rooms"].tolist() == [2.0, 5.0, 
                                         3.0, 4.0]
     assert result["price"].tolist() == [20, 50, 40, 60]

# собираем один данные для нескольких тестов
# %%writefile conftest.py
# import pandas as pd
# import pytest


#@pytest.fixture
#def sample_data():
#     return pd.DataFrame({
#         "object_id": ["a", "b"],
#         "target": [0, 1],
#         "color_intensity": [5.0, 2.3],
#         "alcohol": [13.2, 12.1],
#     })

